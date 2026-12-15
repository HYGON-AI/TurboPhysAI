# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""CPU regression tests for Kairos 3.2 HCU optimizations."""

from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch

from turbo_physai.optimizations.models.kairos32 import (
    apex_compat,
    catalog,
    dit_ops,
    fla_autotune,
    qwen_encoder,
    scheduler_cache,
    selective_grad_ckpt,
    sync_and_cache,
    vae_embedder,
    zero1_fast_ops,
)


@pytest.mark.parametrize("supported", [False, True])
def test_apex_backward_signature(monkeypatch, supported):
    ext = Mock()
    proxy = apex_compat._FusedLayerNormCudaProxy(ext)
    monkeypatch.setattr(apex_compat, "_supports_memory_efficient_bwd", lambda: supported)
    args = ("dy", "inv", "x", [4], "w", 1e-6)
    assert proxy.forward_affine is ext.forward_affine
    proxy.rms_backward_affine(*args, False)
    expected = (*args, False) if supported else args
    ext.rms_backward_affine.assert_called_once_with(*expected)
    if not supported:
        with pytest.raises(RuntimeError):
            proxy.rms_backward_affine(*args, True)


def test_fla_aliases_and_nested_autotune():
    aliases = {s.target.split(".")[-1]: s.aliases for s in catalog.FLA_TRITON_AUTOTUNE_COMPAT.specs}
    prefix = "kairos.pipelines.diffsynth._impl.fla_local"
    for op in ("gated_delta_rule", "delta_rule", "comba", "kda"):
        name = "chunk_gated_delta_rule_fwd_h"
        assert f"{prefix}.ops.{op}.chunk.{name}" in aliases[name]
    for name in ("prepare_position_ids", "logsumexp_fwd"):
        assert f"{prefix}.ops.utils.{name}" in aliases[name]
    assert f"{prefix}.modules.fused_linear_cross_entropy.logsumexp_fwd" in aliases["logsumexp_fwd"]

    tuner = NS(
        configs=[
            NS(kwargs={"BV": b}, num_warps=w, num_stages=s, num_ctas=1)
            for b, w, s in [(32, 4, 2), (32, 4, 3), (64, 4, 4), (64, 32, 3)]
        ]
    )
    kernel = NS(fn=tuner)
    fla_autotune._sanitize_max_warps(kernel)
    fla_autotune._sanitize_num_stages_one(kernel)
    assert [(c.kwargs["BV"], c.num_warps, c.num_stages) for c in tuner.configs] == [
        (32, 4, 1),
        (64, 4, 1),
    ]
    grpo = NS(configs=[NS(num_warps=32)])
    fla_autotune._sanitize_max_warps(grpo, replace_32=True)
    assert grpo.configs[0].num_warps == 16


def test_cleanup_window():
    from contextlib import nullcontext

    assert sync_and_cache.noop_cacher_hook(None, None, None) is None
    loss = sync_and_cache.training_loss_skip_barrier_wrapper(lambda pipe: pipe.call_count % 1, {})
    assert loss(NS()) != 0
    empty = Mock()
    cleanup = sync_and_cache.cuda_empty_cache_wrapper(empty, {})
    accumulate = sync_and_cache.accelerator_accumulate_wrapper(lambda self, m: nullcontext(), {})
    forward = sync_and_cache.wan_training_forward_wrapper(lambda self: None, {})
    backward = sync_and_cache.accelerator_backward_wrapper(lambda self: None, {})
    train_mod = NS(training=True)
    eval_mod = NS(training=False)

    with patch("gc.freeze") as freeze:
        # Normal training step inside accumulate(): skips the single post-forward empty_cache.
        for i in range(2):
            with accumulate(None, train_mod):
                forward(train_mod)
                cleanup()  # skipped once
                cleanup()  # second call in the same window is NOT skipped
                backward(None)
                cleanup()  # after backward is NOT skipped
            assert empty.call_count == (i + 1) * 2
        freeze.assert_called_once()

    # Non-standard forward outside accumulate() must never suppress empty_cache.
    empty.reset_mock()
    forward(train_mod)
    cleanup()
    assert empty.call_count == 1

    # Forward in eval mode or no_grad() inside accumulate() must never suppress empty_cache.
    with accumulate(None, eval_mod):
        forward(eval_mod)
        cleanup()
    assert empty.call_count == 2
    with accumulate(None, train_mod), torch.no_grad():
        forward(train_mod)
        cleanup()
    assert empty.call_count == 3

    # Early exit without backward resets the window on accumulate() exit.
    with accumulate(None, train_mod):
        forward(train_mod)
    cleanup()
    assert empty.call_count == 4

    # Exception between forward and backward: empty_cache in except handler and after exit both run.
    with pytest.raises(RuntimeError):
        with accumulate(None, train_mod):
            forward(train_mod)
            try:
                raise RuntimeError("boom")
            except RuntimeError:
                cleanup()
                raise
    assert empty.call_count == 5
    cleanup()
    assert empty.call_count == 6


@pytest.mark.parametrize("bucket", [False, True])
def test_qwen_batch_and_prompt_cache(monkeypatch, bucket):
    monkeypatch.setenv("KAIROS_VLM_PROMPT_CACHE", "1")
    monkeypatch.setenv("KAIROS_VLM_STATIC_BUCKETS", str(int(bucket)))
    monkeypatch.setenv("KAIROS_VLM_SKIP_LM_HEAD", "1")
    hidden = torch.arange(32).reshape(2, 4, 4).float()
    backbone = Mock(return_value=NS(last_hidden_state=hidden)) if bucket else None
    encoder = Mock(model=backbone, dtype=torch.float32, return_value=NS(hidden_states=[hidden]))
    processor = Mock(
        return_value=dict(
            input_ids=torch.ones(2, 4, dtype=torch.long),
            attention_mask=torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]]),
        )
    )
    qwen = NS(
        text_encoder=encoder,
        processor=processor,
        kairos_rm_sys_prompt_in_vlm=True,
        tokenizer_max_length=64,
        prompt_template_encode_start_idx=1,
        _apply_chat_template=str,
    )
    images = [torch.zeros(3, 4, 4), torch.ones(3, 4, 4)]
    for _ in range(2):
        out, mask = qwen_encoder.get_qwen_prompt_embeds_batched(
            qwen, ["pick", "place"], images, device="cpu"
        )
        assert out.shape == (2, 64 if bucket else 3, 4)
        assert mask[:, :3].tolist() == [[True, True, False], [True, True, True]]
        assert not mask[:, 3:].any()
        torch.testing.assert_close(out[mask], hidden[:, 1:][mask[:, :3]])
    encoder.to.assert_called_once()
    processor.assert_called_once()
    if bucket:
        backbone.assert_called_once()
        assert not backbone.call_args.kwargs["use_cache"]
    else:
        encoder.assert_called_once()


def test_qwen_prompt_cache_distinguishes_shape_dtype_and_mode(monkeypatch):
    monkeypatch.setenv("KAIROS_VLM_PROMPT_CACHE", "1")
    monkeypatch.setenv("KAIROS_VLM_STATIC_BUCKETS", "0")
    monkeypatch.setenv("KAIROS_VLM_SKIP_LM_HEAD", "1")
    hidden = torch.arange(12).reshape(1, 3, 4).float()
    backbone = Mock(return_value=NS(last_hidden_state=hidden))
    encoder = Mock(model=backbone, dtype=torch.float32)
    processor = Mock(
        return_value=dict(
            input_ids=torch.ones(1, 3, dtype=torch.long),
            attention_mask=torch.ones(1, 3, dtype=torch.long),
        )
    )
    qwen = NS(
        text_encoder=encoder,
        processor=processor,
        kairos_rm_sys_prompt_in_vlm=True,
        tokenizer_max_length=64,
        prompt_template_encode_start_idx=1,
        _apply_chat_template=str,
    )

    class _FakeImage:
        def __init__(self, arr, mode):
            self._arr = arr
            self.mode = mode

        def __array__(self, dtype=None):
            return np.asarray(self._arr, dtype=dtype)

    # Identical bytes with different shapes, dtypes, and image modes must not collide.
    same_bytes_a = np.zeros((2, 4, 3), dtype=np.uint8)
    same_bytes_b = np.zeros((4, 2, 3), dtype=np.uint8)
    diff_dtype = np.zeros((2, 4, 3), dtype=np.float32)
    mode_rgb = _FakeImage(same_bytes_a, "RGB")
    mode_bgr = _FakeImage(same_bytes_a, "BGR")

    for img in (same_bytes_a, same_bytes_b, diff_dtype, mode_rgb, mode_bgr):
        qwen_encoder.get_qwen_prompt_embeds_batched(qwen, ["same"], [img], device="cpu")
    assert processor.call_count == 5

    # Repeating the exact same image hits the cache.
    qwen_encoder.get_qwen_prompt_embeds_batched(qwen, ["same"], [mode_rgb], device="cpu")
    assert processor.call_count == 5


def test_vae_batch_and_frame_reuse():
    encode = Mock(side_effect=lambda self, videos, device, **kw: videos)
    batch = vae_embedder.wan_vae_encode_wrapper(encode, {})
    clips = [torch.zeros(3, 1, 8, 8), torch.ones(3, 1, 8, 8)]
    torch.testing.assert_close(
        batch(NS(use_parallel=False), clips, device="cpu"), torch.stack(clips)
    )
    assert encode.call_args.kwargs["batch_encode"]

    # Tiled encoding must keep list inputs unstacked with batch_encode=False.
    encode.reset_mock()
    out_tiled = batch(NS(use_parallel=False), clips, device="cpu", tiled=True)
    assert out_tiled is clips
    assert encode.call_args.kwargs["batch_encode"] is False
    assert encode.call_args.kwargs["tiled"] is True

    frames = [Mock(size=(256, 256)) for _ in range(2)]
    latents = torch.arange(96).float().view(2, 4, 3, 2, 2)
    pipe = Mock(vae2=None, device="cpu", torch_dtype=torch.float32)
    pipe.preprocess_image.return_value = torch.ones(1, 4, 2, 2)
    pipe.vae.encode.return_value = torch.full_like(latents[:, :, :1], 9)

    def process(images):
        return vae_embedder.image_embedder_fused_process(
            NS(onload_model_names=("vae",)),
            pipe,
            images,
            torch.zeros_like(latents),
            256,
            256,
            False,
            (34, 34),
            (18, 16),
            input_latents=latents,
            input_video=[[f] for f in frames],
        )

    result = process(frames)
    pipe.vae.encode.assert_not_called()
    torch.testing.assert_close(result["first_frame_latents"], latents[:, :, :1])
    torch.testing.assert_close(result["latents"][:, :, :1], latents[:, :, :1])
    assert (process(frames[::-1])["first_frame_latents"] == 9).all()
    pipe.vae.encode.assert_called_once()
    pipe.vae2 = Mock()
    result = process([frames, frames])
    assert result["first_frame_latents_2"] is pipe.vae2.encode.return_value
    assert pipe.vae2.encode.call_args == pipe.vae.encode.call_args
    assert pipe.vae.encode.call_args.args[0] is pipe.preprocess_video.return_value


def test_scheduler_cache_and_weights():
    sched = NS(
        timesteps=torch.tensor([1000.0, 500.0, 0.0]),
        sigmas=torch.tensor([1.0, 0.5, 0.0]),
        linear_timesteps_weights=torch.tensor([0.2, 1.5, 0.2]),
    )
    t = torch.tensor(500.0)
    noisy = scheduler_cache.scheduler_add_noise(
        sched, torch.tensor([2.0, 4.0]), torch.tensor([10.0, 20.0]), t
    )
    torch.testing.assert_close(noisy, torch.tensor([6.0, 12.0]))
    sched.training_weight = lambda step: scheduler_cache.scheduler_training_weight(sched, step)
    torch.testing.assert_close(sched.training_weight(t), torch.tensor(1.5))
    assert "cpu" in sched._device_cache
    scheduler_cache.scheduler_set_timesteps_wrapper(lambda self: None, {})(sched)
    assert not sched._device_cache
    pipe = NS(
        scheduler=sched,
        _simple_wam_pure_mask=torch.tensor([True, False]),
        _simple_wam_shared_timestep=t,
        simple_wam_cfg={"pure_noise_video_loss_weight": 0.75},
    )
    weight = scheduler_cache.video_loss_weight_wrapper(lambda self, t: None, {})
    torch.testing.assert_close(weight(pipe, t), torch.tensor([0.75, 1.5]))


@pytest.mark.parametrize("stage,override", [(1, ""), (2, ""), (1, "2"), (2, "1")])
def test_zero_buckets_and_sync(monkeypatch, stage, override):
    monkeypatch.setenv("KAIROS_ZERO_STAGE", override)
    monkeypatch.setenv("KAIROS_DS_CONTIGUOUS_GRADS", "1")
    config = {"stage": stage}
    plugin = NS(deepspeed_config={"zero_optimization": config}, zero_stage=stage)
    acc = NS(state=NS(deepspeed_plugin=plugin), gradient_state=NS(plugin_kwargs={}))
    init = zero1_fast_ops.accelerator_zero1_buckets_wrapper(lambda self: None, {})
    init(acc)
    assert plugin.zero_stage == config["stage"] == int(override or stage)
    assert config["reduce_bucket_size"] == 200_000_000
    assert config["allgather_bucket_size"] == 5_000_000_000
    assert config["overlap_comm"] and config["contiguous_gradients"]
    assert acc.gradient_state.plugin_kwargs.get("sync_each_batch", False) == (
        plugin.zero_stage == 2
    )
    monkeypatch.setenv("KAIROS_ZERO_STAGE", "3")
    with pytest.raises(ValueError):
        init(acc)


def test_vae_layout_preserves_values(monkeypatch):
    monkeypatch.setenv("KAIROS_VAE_CHANNELS_LAST_3D", "1")
    torch.manual_seed(42)
    x = torch.randn(2, 3, 4, 5, 6)
    model = NS(encoder=torch.nn.Conv3d(3, 4, 3), conv1=torch.nn.Conv2d(3, 4, 1))
    ref = model.encoder(x)
    y = vae_embedder.vae_patchify_wrapper(lambda v: v, {})(x)
    assert y.is_contiguous(memory_format=torch.channels_last_3d)
    encode = vae_embedder.vae_encoder_layout_wrapper(lambda m, v, s: m.encoder(v), {})
    torch.testing.assert_close(encode(model, y, None), ref)
    assert model.conv1.weight.is_contiguous(memory_format=torch.channels_last)


def test_zero_overlap_dispatch(monkeypatch):
    monkeypatch.setenv("KAIROS_DS_TRUE_OVERLAP", "1")
    tensor, original = Mock(), Mock()
    opt = Mock(overlap_comm=True, partition_gradients=False, contiguous_gradients=False)
    opt.unflatten.return_value = ["reduced"]
    fn = zero1_fast_ops.allreduce_and_copy_wrapper(original, {})
    with patch("torch.cuda.current_stream", return_value="compute"), patch("torch.cuda.stream"):
        fn(opt, [tensor], torch.bfloat16)
        opt.reduction_stream.wait_stream.assert_called_once_with("compute")
        tensor.record_stream.assert_called_once_with(opt.reduction_stream)
        tensor.copy_.assert_called_once_with("reduced")
        original.assert_not_called()
        for flag in ("partition_gradients", "contiguous_gradients"):
            with patch.object(opt, flag, True):
                fn(opt, [tensor], torch.bfloat16)
                original.assert_called_once()
                original.reset_mock()


@pytest.mark.parametrize("layers", ["", "0", "1"])
def test_compile_and_checkpoint_dispatch(monkeypatch, layers):
    monkeypatch.delenv("TURBO_PHYSAI_DISABLE_TORCH_COMPILE", raising=False)
    monkeypatch.setenv("KAIROS_GRAD_CKPT_LAYERS", layers)
    monkeypatch.setenv("KAIROS_COMPILE_DIT_BLOCKS", "1")
    seen = []

    def layer(**kw):
        ckpt = kw["layer_idx"] < int(layers or 2)
        assert kw["use_gradient_checkpointing"] == kw["use_gradient_checkpointing_offload"] == ckpt
        assert ("gradient_checkpointing_level" in kw) == ckpt
        assert not kw["freqs_d"]["video"].is_complex()
        assert kw["t_mod_d"]["video"].shape[0] == 2
        seen.append(kw["layer_idx"])
        return kw["tokens_all"], kw["kv_cache"]

    def mot():
        pass

    monkeypatch.setitem(mot.__globals__, "forward_one_layer", layer)
    monkeypatch.setitem(mot.__globals__, "_forward_one_layer", layer)
    forward = selective_grad_ckpt.mot_dit_blocks_forward_wrapper(mot, {"grad_ckpt_layers": 2})
    with patch("torch.compile", side_effect=lambda f, **kw: f) as compile_fn:
        for _ in range(2):
            forward(
                {"video": NS(attn_method="flex", num_layers=3)},
                {},
                {"video": torch.zeros(2, 3)},
                {"video": torch.ones(2, dtype=torch.complex64)},
                {},
                {"video": torch.zeros(1, 1, 2, 3)},
                2,
                use_gradient_checkpointing=True,
                use_gradient_checkpointing_offload=True,
            )
        assert compile_fn.call_count == 3 - int(layers or 2)
    assert seen == [0, 1, 2] * 2


def test_disable_torch_compile_switch_and_dependency(monkeypatch):
    assert catalog.SELECTIVE_GRAD_CKPT.definition.depends_on == ("kairos32.dit.real_rope",)

    def orig_mot():
        return "orig"

    def orig_flex():
        return "flex"

    monkeypatch.setenv("TURBO_PHYSAI_DISABLE_TORCH_COMPILE", "1")
    assert selective_grad_ckpt.mot_dit_blocks_forward_wrapper(orig_mot, {}) is orig_mot
    assert dit_ops.flex_dispatch_wrapper(orig_flex, {}) is orig_flex
