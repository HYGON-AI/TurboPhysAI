# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""CPU unit tests for Kairos 3.2 HCU adaptation and optimization Groups."""

from __future__ import annotations

import os
import sys
import types
import unittest
from unittest import mock

import torch

from turbo_physai.optimizations.models.kairos32 import (
    apex_compat,
    dit_ops,
    fla_autotune,
    inductor_cache_compat,
    qwen_encoder,
    scheduler_cache,
    selective_grad_ckpt,
    sync_and_cache,
    vae_embedder,
    zero1_fast_ops,
)


class _DummyConfig:
    def __init__(self, kwargs, num_warps=4, num_stages=2, num_ctas=1):
        self.kwargs = dict(kwargs)
        self.num_warps = num_warps
        self.num_stages = num_stages
        self.num_ctas = num_ctas


class _DummyImage:
    def __init__(self, size=(256, 256), tag="img"):
        self.size = size
        self.tag = tag

    def resize(self, size):
        return _DummyImage(size=size, tag=self.tag)


class Kairos32OptimizationsTest(unittest.TestCase):
    def test_inductor_cache_compat_handles_missing_and_present_backend(self):
        fake_ac = types.ModuleType("torch._inductor.runtime.autotune_cache")
        with mock.patch.dict(
            sys.modules, {"torch._inductor.runtime.autotune_cache": fake_ac}
        ):
            inductor_cache_compat.install()
            self.assertFalse(hasattr(fake_ac, "_LocalAutotuneCacheBackend"))

            class _Backend:
                pass

            fake_ac._LocalAutotuneCacheBackend = _Backend
            inductor_cache_compat.install()
            self.assertTrue(getattr(_Backend, "_kairos_atomic_put", False))
            self.assertTrue(callable(_Backend._put))

    def test_apex_compat_proxy_omits_memory_efficient_arg(self):
        calls = []

        class _FakeExt:
            def forward_affine(self, *args):
                calls.append(("forward_affine", args))
                return ("ok",)

            def rms_backward_affine(self, *args):
                calls.append(("rms_backward_affine", args))
                return ("dx", "dw")

        proxy = apex_compat._FusedLayerNormCudaProxy(_FakeExt())
        with mock.patch.object(
            apex_compat, "_supports_memory_efficient_bwd", return_value=False
        ):
            self.assertEqual(proxy.forward_affine(1, 2), ("ok",))
            self.assertEqual(
                proxy.rms_backward_affine("dy", "inv", "x", [4], "w", 1e-6, False),
                ("dx", "dw"),
            )
            self.assertEqual(
                calls[-1], ("rms_backward_affine", ("dy", "inv", "x", [4], "w", 1e-6))
            )
            with self.assertRaises(RuntimeError):
                proxy.rms_backward_affine("dy", "inv", "x", [4], "w", 1e-6, True)

    def test_fla_autotune_sanitizes_warps_and_stages(self):
        kernel = types.SimpleNamespace(
            configs=[
                _DummyConfig({"BD": 16}, num_warps=8),
                _DummyConfig({"BD": 16}, num_warps=32),
            ]
        )
        fla_autotune._sanitize_max_warps(kernel, max_warps=16, replace_32=False)
        self.assertEqual([c.num_warps for c in kernel.configs], [8])

        grpo_kernel = types.SimpleNamespace(
            configs=[_DummyConfig({}, num_warps=32, num_stages=4)]
        )
        fla_autotune._sanitize_max_warps(grpo_kernel, max_warps=16, replace_32=True)
        self.assertEqual([c.num_warps for c in grpo_kernel.configs], [16])

        delta_kernel = types.SimpleNamespace(
            configs=[
                _DummyConfig({"BV": 32}, num_warps=4, num_stages=2),
                _DummyConfig({"BV": 32}, num_warps=4, num_stages=3),
                _DummyConfig({"BV": 64}, num_warps=4, num_stages=4),
            ]
        )
        fla_autotune._sanitize_num_stages_one(delta_kernel)
        self.assertEqual(len(delta_kernel.configs), 2)
        self.assertTrue(all(c.num_stages == 1 for c in delta_kernel.configs))

    def test_fla_aliases_and_nested_autotune(self):
        from turbo_physai.optimizations.models.kairos32.catalog import (
            FLA_TRITON_AUTOTUNE_COMPAT,
        )

        by_suffix = {
            s.target.rsplit(".", 1)[-1]: s.aliases
            for s in FLA_TRITON_AUTOTUNE_COMPAT.specs
        }
        for mod in ("gated_delta_rule", "delta_rule", "comba", "kda"):
            self.assertIn(
                f"kairos.pipelines.diffsynth._impl.fla_local.ops.{mod}.chunk."
                "chunk_gated_delta_rule_fwd_h",
                by_suffix["chunk_gated_delta_rule_fwd_h"],
            )
        self.assertIn(
            "kairos.pipelines.diffsynth._impl.fla_local.ops.utils.prepare_position_ids",
            by_suffix["prepare_position_ids"],
        )
        self.assertIn(
            "kairos.pipelines.diffsynth._impl.fla_local.ops.utils.logsumexp_fwd",
            by_suffix["logsumexp_fwd"],
        )
        self.assertIn(
            "kairos.pipelines.diffsynth._impl.fla_local.modules."
            "fused_linear_cross_entropy.logsumexp_fwd",
            by_suffix["logsumexp_fwd"],
        )

        tuner = types.SimpleNamespace(
            configs=[
                _DummyConfig({}, num_warps=4, num_stages=2),
                _DummyConfig({}, num_warps=32, num_stages=3),
            ]
        )
        kernel = types.SimpleNamespace(fn=tuner)
        fla_autotune._sanitize_max_warps(kernel)
        fla_autotune._sanitize_num_stages_one(kernel)
        self.assertEqual([(c.num_warps, c.num_stages) for c in tuner.configs], [(4, 1)])

    def test_sync_and_cache_skips_barrier_and_step_cleanup_window(self):
        self.assertIsNone(sync_and_cache.noop_cacher_hook(None, None, None))

        barrier_hits = []

        class _Pipe:
            def training_loss(self):
                if not hasattr(self, "call_count"):
                    self.call_count = 0
                if self.call_count % 1 == 0:
                    barrier_hits.append(True)
                self.call_count += 1
                return "loss"

        pipe = _Pipe()
        wrapped_loss = sync_and_cache.training_loss_skip_barrier_wrapper(
            _Pipe.training_loss, {}
        )
        self.assertEqual(wrapped_loss(pipe), "loss")
        self.assertEqual(wrapped_loss(pipe), "loss")
        self.assertEqual(barrier_hits, [])

        cache_calls = []
        cache_wrapped = sync_and_cache.cuda_empty_cache_wrapper(
            lambda: cache_calls.append(1), {}
        )
        fwd_wrapped = sync_and_cache.wan_training_forward_wrapper(
            lambda self, x: x, {}
        )
        bwd_wrapped = sync_and_cache.accelerator_backward_wrapper(
            lambda self, loss: None, {}
        )

        # Outside forward->backward window, empty_cache executes normally.
        sync_and_cache._set_post_forward_cleanup_window(False)
        cache_wrapped()
        self.assertEqual(len(cache_calls), 1)

        # First forward calls gc.freeze() once and suppresses step empty_cache().
        with mock.patch("gc.freeze") as mock_freeze:
            fwd_wrapped(object(), "batch")
            self.assertEqual(mock_freeze.call_count, 1)
            cache_wrapped()
            self.assertEqual(len(cache_calls), 1)

            # Entering backward ends the window.
            bwd_wrapped(object(), "loss")
            cache_wrapped()
            self.assertEqual(len(cache_calls), 2)

            # Second forward does not call gc.freeze() again.
            fwd_wrapped(object(), "batch")
            self.assertEqual(mock_freeze.call_count, 1)
            bwd_wrapped(object(), "loss")

    def test_qwen_batch_encoding_and_prompt_cache(self):
        to_calls = []
        proc_calls = []
        enc_calls = []

        class _FakeTextEncoder:
            dtype = torch.float32
            config = types.SimpleNamespace(hidden_size=4)

            def to(self, device=None, dtype=None):
                to_calls.append((device, dtype))
                return self

            def __call__(self, input_ids, attention_mask, output_hidden_states=True):
                del output_hidden_states
                enc_calls.append(tuple(input_ids.shape))
                bsz, seq = input_ids.shape
                hidden = torch.arange(bsz * seq * 4, dtype=torch.float32).reshape(
                    bsz, seq, 4
                )
                return types.SimpleNamespace(hidden_states=[hidden])

        class _FakeQwen:
            kairos_rm_sys_prompt_in_vlm = True
            system_prompt = ""
            tokenizer_max_length = 64
            prompt_template_encode_start_idx = 1
            max_pixels = 448 * 448

            def __init__(self):
                self.text_encoder = _FakeTextEncoder()

            def _apply_chat_template(self, messages):
                return str(messages)

            def processor(self, text, images, **kwargs):
                del kwargs
                proc_calls.append((len(text), images))
                bsz = len(text)
                return {
                    "input_ids": torch.ones((bsz, 4), dtype=torch.long),
                    "attention_mask": torch.tensor(
                        [[1, 1, 1, 0], [1, 1, 1, 1]][:bsz], dtype=torch.long
                    ),
                }

        with mock.patch.dict(os.environ, {"KAIROS_VLM_PROMPT_CACHE": "1"}):
            encoder = _FakeQwen()
            qwen_encoder._ensure_encoder_cache_attrs(encoder)
            imgs = [torch.zeros((3, 4, 4)), torch.ones((3, 4, 4))]
            emb1, mask1 = qwen_encoder.get_qwen_prompt_embeds_batched(
                encoder,
                ["pick cup", "place cup"],
                images=imgs,
                device=torch.device("cpu"),
                dtype=torch.float32,
            )
            emb2, mask2 = qwen_encoder.get_qwen_prompt_embeds_batched(
                encoder,
                ["pick cup", "place cup"],
                images=imgs,
                device=torch.device("cpu"),
                dtype=torch.float32,
            )

        self.assertEqual(len(to_calls), 1)
        self.assertEqual(len(proc_calls), 1)
        self.assertEqual(len(enc_calls), 1)
        self.assertEqual(tuple(emb1.shape), (2, 3, 4))
        self.assertEqual(mask1.tolist(), [[True, True, False], [True, True, True]])
        self.assertTrue(torch.equal(emb1, emb2))
        self.assertTrue(torch.equal(mask1, mask2))

        with mock.patch.dict(os.environ, {"KAIROS_VLM_STATIC_BUCKETS": "1",
                                         "KAIROS_VLM_PROMPT_CACHE": "1"}):
            encoder = _FakeQwen()
            encoder.text_encoder.model = mock.Mock(return_value=types.SimpleNamespace(
                last_hidden_state=torch.arange(32).reshape(2, 4, 4).float()))
            for _ in range(2):
                embeds, mask = qwen_encoder.get_qwen_prompt_embeds_batched(
                    encoder, ["pick cup", "place cup"], images=imgs,
                    device=torch.device("cpu"), dtype=torch.float32)
                self.assertEqual(tuple(embeds.shape), (2, 64, 4))
                torch.testing.assert_close(embeds[:, :3], emb1)
                self.assertFalse(mask[:, 3:].any())
            encoder.text_encoder.model.assert_called_once()
            self.assertFalse(encoder.text_encoder.model.call_args.kwargs["use_cache"])

    def test_vae_batch_encode_and_frame0_latent_reuse(self):
        seen = []

        class _FakeVAE:
            use_parallel = False

            def encode(
                self,
                videos,
                device,
                tiled=False,
                tile_size=(34, 34),
                tile_stride=(18, 16),
                batch_encode=False,
            ):
                del device, tiled, tile_size, tile_stride
                seen.append((type(videos), getattr(videos, "shape", None), batch_encode))
                return videos

        wrapped_encode = vae_embedder.wan_vae_encode_wrapper(_FakeVAE.encode, {})
        vae = _FakeVAE()
        v_list = [torch.zeros(3, 1, 8, 8), torch.ones(3, 1, 8, 8)]
        out = wrapped_encode(vae, v_list, device="cpu", batch_encode=False)
        self.assertEqual(tuple(out.shape), (2, 3, 1, 8, 8))
        self.assertEqual(seen[-1][2], True)

        # Frame-0 latent reuse skips pipe.vae.encode when input_image[i] is input_video[i][0].
        vae_encode_calls = []
        f0 = _DummyImage(size=(256, 256), tag="f0")
        f1 = _DummyImage(size=(256, 256), tag="f1")
        other = _DummyImage(size=(256, 256), tag="other")

        class _FakePipe:
            torch_dtype = torch.float32
            device = torch.device("cpu")
            vae2 = None
            dit = types.SimpleNamespace(
                video_dit=types.SimpleNamespace(fuse_vae_embedding_in_latents=True)
            )

            def load_models_to_device(self, names):
                del names

            def preprocess_image(self, image):
                del image
                return torch.ones((1, 4, 2, 2))

            class _V:
                @staticmethod
                def encode(images, **kwargs):
                    del kwargs
                    vae_encode_calls.append(len(images))
                    return torch.full((len(images), 4, 1, 2, 2), 9.0)

            vae = _V()

        unit = types.SimpleNamespace(onload_model_names=("vae",))
        input_latents = torch.arange(2 * 4 * 3 * 2 * 2, dtype=torch.float32).reshape(
            2, 4, 3, 2, 2
        )
        latents = torch.zeros_like(input_latents)
        res = vae_embedder.image_embedder_fused_process(
            unit,
            _FakePipe(),
            input_image=[f0, f1],
            latents=latents,
            height=256,
            width=256,
            tiled=False,
            tile_size=(34, 34),
            tile_stride=(18, 16),
            input_latents=input_latents,
            input_video=[[f0, other], [f1, other]],
        )
        self.assertEqual(vae_encode_calls, [])
        self.assertTrue(torch.equal(res["first_frame_latents"], input_latents[:, :, :1]))
        self.assertTrue(torch.equal(res["latents"][:, :, :1], input_latents[:, :, :1]))

        # Non-first-frame image falls back to pipe.vae.encode.
        res_fb = vae_embedder.image_embedder_fused_process(
            unit,
            _FakePipe(),
            input_image=[other, other],
            latents=torch.zeros_like(input_latents),
            height=256,
            width=256,
            tiled=False,
            tile_size=(34, 34),
            tile_stride=(18, 16),
            input_latents=input_latents,
            input_video=[[f0, other], [f1, other]],
        )
        self.assertEqual(vae_encode_calls, [2])
        self.assertTrue(torch.all(res_fb["first_frame_latents"] == 9.0))

    def test_scheduler_cache_and_video_loss_weight(self):
        class _FakeScheduler:
            def __init__(self):
                self.timesteps = torch.tensor([1000.0, 500.0, 0.0])
                self.sigmas = torch.tensor([1.0, 0.5, 0.0])
                self.linear_timesteps_weights = torch.tensor([0.2, 1.5, 0.2])

            def set_timesteps(self):
                self.timesteps = torch.tensor([1000.0, 250.0, 0.0])

        sched = _FakeScheduler()
        set_ts = scheduler_cache.scheduler_set_timesteps_wrapper(
            _FakeScheduler.set_timesteps, {}
        )
        sample = torch.tensor([2.0, 4.0])
        noise = torch.tensor([10.0, 20.0])
        noisy = scheduler_cache.scheduler_add_noise(
            sched, sample, noise, torch.tensor(500.0)
        )
        self.assertTrue(torch.allclose(noisy, torch.tensor([6.0, 12.0])))
        weight = scheduler_cache.scheduler_training_weight(sched, torch.tensor(500.0))
        self.assertAlmostEqual(float(weight), 1.5, places=6)
        self.assertIn("cpu", sched._device_cache)
        set_ts(sched)
        self.assertEqual(sched._device_cache, {})

        def _orig_video_loss_weight(self, timestep):
            del self, timestep
            return None

        wrapped_vlw = scheduler_cache.video_loss_weight_wrapper(
            _orig_video_loss_weight, {}
        )
        pipe = types.SimpleNamespace(
            scheduler=types.SimpleNamespace(
                training_weight=lambda t: scheduler_cache.scheduler_training_weight(
                    sched, t
                )
            ),
            _simple_wam_pure_mask=torch.tensor([True, False]),
            _simple_wam_shared_timestep=torch.tensor(250.0),
            simple_wam_cfg={"pure_noise_video_loss_weight": 0.75},
        )
        out_w = wrapped_vlw(pipe, torch.tensor(250.0))
        self.assertTrue(torch.allclose(out_w, torch.tensor([0.75, 1.5])))

    def test_dit_real_rope_matches_complex_fp64_reference_and_gradients(self):
        torch.manual_seed(0)
        bsz, seq, heads, head_dim = 2, 7, 4, 16
        x_ref = torch.randn(bsz, seq, heads * head_dim, dtype=torch.float32, requires_grad=True)
        x_opt = x_ref.detach().clone().requires_grad_(True)
        angles = torch.randn(1, seq, 1, head_dim // 2, dtype=torch.float64)
        freqs = torch.polar(torch.ones_like(angles), angles)

        # Reference upstream FP64 complex RoPE
        xr_ref = x_ref.reshape(bsz, seq, heads, head_dim // 2, 2).to(torch.float64)
        y_ref = torch.view_as_real(torch.view_as_complex(xr_ref) * freqs).reshape(
            bsz, seq, heads * head_dim
        ).to(x_ref.dtype)
        y_opt = dit_ops.rope_apply_real(x_opt, freqs, heads)

        self.assertTrue(torch.allclose(y_opt, y_ref, atol=1e-5, rtol=1e-5))
        torch.testing.assert_close(
            dit_ops.rope_apply_real(x_opt, torch.view_as_real(freqs), heads), y_opt
        )
        y_ref.sum().backward()
        y_opt.sum().backward()
        self.assertTrue(torch.allclose(x_opt.grad, x_ref.grad, atol=1e-5, rtol=1e-5))

        # rope_apply_for3d_real delegates identically
        y_3d = dit_ops.rope_apply_for3d_real(x_opt.detach(), 3, freqs, heads)
        self.assertTrue(torch.allclose(y_3d, y_ref.detach(), atol=1e-5, rtol=1e-5))

    def test_zero1_bucket_tuning(self):
        class _FakeAccelerator:
            def __init__(self, stage=1, bucket=50_000_000):
                self.gradient_state = types.SimpleNamespace(plugin_kwargs={})
                self.state = types.SimpleNamespace(
                    deepspeed_plugin=types.SimpleNamespace(
                        deepspeed_config={
                            "zero_optimization": {
                                "stage": stage,
                                "reduce_bucket_size": bucket,
                                "allgather_bucket_size": bucket,
                            }
                        }
                    )
                )

        wrapped_init = zero1_fast_ops.accelerator_zero1_buckets_wrapper(
            _FakeAccelerator.__init__, {"bucket_size": 200_000_000}
        )
        acc1 = _FakeAccelerator.__new__(_FakeAccelerator)
        wrapped_init(acc1, stage=1, bucket=50_000_000)
        z1 = acc1.state.deepspeed_plugin.deepspeed_config["zero_optimization"]
        self.assertEqual(z1["reduce_bucket_size"], 200_000_000)
        self.assertEqual(z1["allgather_bucket_size"], 5_000_000_000)
        self.assertTrue(z1["overlap_comm"])
        self.assertFalse(z1["contiguous_gradients"])
        z1.clear()
        z1["stage"] = 1
        with mock.patch.dict(os.environ, {"KAIROS_DS_CONTIGUOUS_GRADS": "1"}):
            zero1_fast_ops.accelerator_zero1_buckets_wrapper(lambda self: None, {})(acc1)
        self.assertTrue(z1["contiguous_gradients"])
        self.assertEqual(z1["reduce_bucket_size"], 200_000_000)

        acc2 = _FakeAccelerator.__new__(_FakeAccelerator)
        wrapped_init(acc2, stage=2, bucket=50_000_000)
        z2 = acc2.state.deepspeed_plugin.deepspeed_config["zero_optimization"]
        self.assertEqual(z2["reduce_bucket_size"], 200_000_000)
        self.assertTrue(acc2.gradient_state.plugin_kwargs["sync_each_batch"])
        self.assertNotIn("sync_each_batch", acc1.gradient_state.plugin_kwargs)
        with mock.patch.dict(os.environ, {"KAIROS_ZERO_STAGE": "2"}):
            wrapped_init(acc2, stage=1)
            plugin = acc2.state.deepspeed_plugin
            self.assertEqual(plugin.zero_stage, 2)
            self.assertEqual(plugin.deepspeed_config["zero_optimization"]["stage"], 2)
        with mock.patch.dict(os.environ, {"KAIROS_ZERO_STAGE": "3"}):
            with self.assertRaises(ValueError):
                wrapped_init(acc2)

    def test_optimizer_and_ema_boundaries(self):
        state = types.SimpleNamespace(sync_gradients=False)
        log = mock.Mock()
        save = mock.Mock()
        on_step = sync_and_cache.optimizer_step_wrapper(log, {})
        with mock.patch.dict(sys.modules, {"accelerate.state": types.SimpleNamespace(
            GradientState=lambda: state)}):
            write = sync_and_cache.ema_save_wrapper(save, {})
            for i in range(8):
                state.sync_gradients = (i + 1) % 4 == 0
                on_step(None, state, None)
                write(None, "step.safetensors")
        self.assertEqual(log.call_count, 2)
        self.assertEqual(save.call_count, 2)

    def test_vae_layout_preserves_values(self):
        x = torch.randn(2, 3, 4, 5, 6)
        convert = vae_embedder.vae_patchify_wrapper(lambda v: v, {})
        model = types.SimpleNamespace(encoder=torch.nn.Conv3d(3, 4, 3), conv1=torch.nn.Conv2d(3, 4, 1))
        encode = vae_embedder.vae_encoder_layout_wrapper(lambda m, v, s: m.encoder(v), {})
        ref = model.encoder(x)
        with mock.patch.dict(os.environ, {"KAIROS_VAE_CHANNELS_LAST_3D": "1"}):
            y = convert(x)
            self.assertTrue(y.is_contiguous(memory_format=torch.channels_last_3d))
            torch.testing.assert_close(encode(model, y, None), ref)
            self.assertTrue(model.conv1.weight.is_contiguous(memory_format=torch.channels_last))

    def test_zero1_overlap_dispatch(self):
        stream, tensor, original = mock.Mock(), mock.Mock(), mock.Mock()
        opt = types.SimpleNamespace(overlap_comm=True, partition_gradients=False,
            contiguous_gradients=False, reduction_stream=stream, dp_process_group="dp",
            _clear_previous_reduced_grads=mock.Mock(), allreduce_bucket=mock.Mock(),
            unflatten=mock.Mock(return_value=["reduced"]))
        fn = zero1_fast_ops.allreduce_and_copy_wrapper(original, {})
        with mock.patch("torch.cuda.current_stream", return_value="compute"), \
                mock.patch("torch.cuda.stream"), mock.patch.dict(os.environ, {"KAIROS_DS_TRUE_OVERLAP":"1"}):
            fn(opt, [tensor], torch.bfloat16)
            stream.wait_stream.assert_called_once_with("compute")
            tensor.record_stream.assert_called_once_with(stream)
            tensor.copy_.assert_called_once_with("reduced")
            original.assert_not_called()
            opt.contiguous_gradients = True
            fn(opt, [tensor], torch.bfloat16)
            original.assert_called_once()

    def test_compile_non_checkpointed_layers_only(self):
        def eager(**kw):
            self.assertIn("gradient_checkpointing_level", kw)
            return kw["tokens_all"], kw["kv_cache"]

        def inner(**kw):
            self.assertNotIn("gradient_checkpointing_level", kw)
            self.assertFalse(kw["freqs_d"]["video"].is_complex())
            self.assertEqual(kw["t_mod_d"]["video"].shape[0], 2)
            return kw["tokens_all"], kw["kv_cache"]

        ns = {"forward_one_layer": eager, "_forward_one_layer": inner}
        exec("def mot(): pass", ns)
        fn = selective_grad_ckpt.mot_dit_blocks_forward_wrapper(ns["mot"], {})
        dit = {"video": types.SimpleNamespace(attn_method="flex", num_layers=3)}
        with mock.patch.dict(os.environ, {"KAIROS_COMPILE_DIT_BLOCKS":"1",
                                         "KAIROS_GRAD_CKPT_LAYERS":"1"}), \
                mock.patch("torch.compile", side_effect=lambda f, **kw: f) as compile_fn:
            for _ in range(2):
                fn(dit, {}, {"video": torch.zeros(2, 3)}, {"video": torch.ones(2, dtype=torch.complex64)},
                   {}, {"video":torch.zeros(1, 1, 2, 3)}, 2, use_gradient_checkpointing=True)
            self.assertEqual(compile_fn.call_count, 2)

    def test_selective_grad_ckpt_per_layer_gating(self):
        recorded = []

        def forward_one_layer(**kwargs):
            recorded.append(
                (
                    kwargs["layer_idx"],
                    kwargs["use_gradient_checkpointing"],
                    kwargs["use_gradient_checkpointing_offload"],
                )
            )
            return kwargs["tokens_all"], kwargs["kv_cache"]

        # Build a dummy original whose __globals__ contains forward_one_layer
        ns = {"forward_one_layer": forward_one_layer}
        exec("def _orig_mot(*a, **kw): pass", ns)
        wrapped_mot = selective_grad_ckpt.mot_dit_blocks_forward_wrapper(
            ns["_orig_mot"], {"grad_ckpt_layers": 2}
        )
        dit_d = {"video": types.SimpleNamespace(attn_method="flex", num_layers=4)}

        with mock.patch.dict(os.environ, {"KAIROS_GRAD_CKPT_LAYERS": ""}, clear=False):
            wrapped_mot(
                dit_d=dit_d,
                attention_mask_d={},
                embed_d={"video": "tok"},
                freqs_d={},
                context_d={},
                t_mod_d={},
                video_seq_len=16,
                use_gradient_checkpointing=True,
                use_gradient_checkpointing_offload=True,
            )
        self.assertEqual(
            recorded,
            [(0, True, True), (1, True, True), (2, False, False), (3, False, False)],
        )

        recorded.clear()
        with mock.patch.dict(os.environ, {"KAIROS_GRAD_CKPT_LAYERS": "0"}, clear=False):
            wrapped_mot(
                dit_d=dit_d,
                attention_mask_d={},
                embed_d={"video": "tok"},
                freqs_d={},
                context_d={},
                t_mod_d={},
                video_seq_len=16,
                use_gradient_checkpointing=True,
                use_gradient_checkpointing_offload=True,
            )
        self.assertTrue(all(not ckpt and not off for _, ckpt, off in recorded))


if __name__ == "__main__":
    unittest.main()
