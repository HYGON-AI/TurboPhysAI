# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""CPU numerical tests using tiny real upstream experts, without weights/data.

Install the FastWAM model dependencies and expose its src/ on PYTHONPATH.
No model download, simulator or accelerator is needed for these tests.
"""

import importlib
import os
import subprocess
import sys
import textwrap
from types import SimpleNamespace
from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("einops")
pytest.importorskip("fastwam.models.wan22.fastwam")
pytestmark = pytest.mark.model_deps

UP = "fastwam.models.wan22"
OPT = "turbo_physai.optimizations.models.fastwam"


def module(prefix, name):
    return importlib.import_module(f"{prefix}.{name}")


def experts(prefix, checkpoint=False):
    shared = dict(hidden_dim=16, ffn_dim=32, text_dim=12, freq_dim=8,
                  eps=1e-6, num_heads=2, attn_head_dim=12, num_layers=1,
                  use_gradient_checkpointing=checkpoint)
    video = module(prefix, "wan_video_dit").WanVideoDiT(
        **shared, in_dim=4, out_dim=4, patch_size=(1, 2, 2),
        has_image_input=False, seperated_timestep=True,
        video_attention_mask_mode="first_frame_causal",
    )
    action = module(prefix, "action_dit").ActionDiT(**shared, action_dim=3)
    return video, action


@pytest.fixture(autouse=True)
def eager(monkeypatch):
    monkeypatch.setenv("TURBO_PHYSAI_DISABLE_TORCH_COMPILE", "1")
    torch.set_num_threads(1)


@pytest.mark.parametrize("checkpoint", [False, True])
@pytest.mark.parametrize("variant,cls_name", [
    ("fastwam", "FastWAM"), ("fastwam_joint", "FastWAMJoint"),
    ("fastwam_idm", "FastWAMIDM"), ("fastwam_optional_idm", "FastWAMOptionalIDM"),
])
def test_training_loss_and_all_parameter_gradients(variant, cls_name, checkpoint):
    def make(prefix):
        use_checkpoint = checkpoint and prefix == OPT
        video, action = experts(prefix, use_checkpoint)
        mot = module(prefix, "mot").MoT(
            {"video": video, "action": action}, mot_checkpoint_mixed_attn=use_checkpoint,
        )
        model = getattr(module(prefix, variant), cls_name)(
            video, action, mot, torch.nn.Identity(), text_dim=12,
        )
        model.video_cond_noise_prob = 0.5
        model.action_idm_prob = 0.5
        return model

    torch.manual_seed(7)
    reference, optimized = make(UP), make(OPT)
    optimized.load_state_dict(reference.state_dict(), strict=True)
    latent = torch.randn(2, 4, 2, 4, 4)
    inputs = dict(
        input_latents=latent, first_frame_latents=latent[:, :, :1].clone(),
        context=torch.randn(2, 3, 12),
        context_mask=torch.tensor([[True, True, False], [True, True, True]]),
        action=torch.randn(2, 4, 3),
        action_is_pad=torch.tensor([[False, False, True, True], [False] * 4]),
        image_is_pad=None, fuse_vae_embedding_in_latents=True,
    )
    losses = []
    for model in (reference, optimized):
        model.build_inputs = lambda sample, tiled=False: inputs
        torch.manual_seed(123)
        loss, _ = model.training_loss({})
        loss.backward()
        losses.append(loss.detach())
    torch.testing.assert_close(losses[0], losses[1], rtol=1e-5, atol=1e-6)
    ref_params = dict(reference.named_parameters())
    for name, param in optimized.named_parameters():
        expected = ref_params[name].grad
        assert (param.grad is None) == (expected is None), name
        if expected is not None:
            torch.testing.assert_close(param.grad, expected, rtol=2e-4, atol=2e-6, msg=name)


@pytest.mark.parametrize("expert_index", [0, 1])
def test_rope_preserves_complex_dtype(expert_index):
    expert = experts(OPT)[expert_index]
    before = expert.freqs
    expert.to(dtype=torch.bfloat16)
    freqs = expert.freqs if isinstance(expert.freqs, tuple) else (expert.freqs,)
    for table in freqs:
        assert table.is_complex()
        assert table.device == next(expert.parameters()).device
    assert expert.freqs is before  # dtype-only casts must not regenerate the cache


def test_video_forward_supports_checkpointing_and_optional_mask():
    model = experts(OPT, checkpoint=True)[0]
    x = torch.randn(2, 4, 2, 4, 4, requires_grad=True)
    output = model(x, torch.ones(2), torch.randn(2, 3, 12),
                   fuse_vae_embedding_in_latents=True)
    assert output.shape == x.shape
    output.square().mean().backward()
    assert torch.isfinite(x.grad).all()


def test_action_forward_matches_reference_with_optional_mask():
    ref, opt = experts(UP)[1], experts(OPT, checkpoint=True)[1]
    opt.load_state_dict(ref.state_dict())
    x = torch.randn(2, 4, 3)
    t = torch.ones(2)
    context = torch.randn(2, 3, 12)
    torch.testing.assert_close(ref(x, t, context), opt(x, t, context))


def test_vae_batch_loop_keeps_order_and_shape():
    from turbo_physai.optimizations.models.fastwam.vae import encode_videos

    videos = torch.randn(3, 3, 5, 4, 4)
    vae = SimpleNamespace(single_encode=lambda video, device: video[:, :2, ::4])
    actual = encode_videos(vae, videos, "cpu")
    torch.testing.assert_close(actual, videos[:, :2, ::4])
    with pytest.raises(NotImplementedError, match="Tiled"):
        encode_videos(vae, videos, "cpu", tiled=True)


def test_vae38_encoder_matches_upstream():
    from turbo_physai.optimizations.models.fastwam.vae import encode_vae38
    upstream = module(UP, "wan_video_vae").VideoVAE38_.encode

    class TinyVAE:
        z_dim = 2

        def clear_cache(self):
            self._enc_feat_map = []

        def encoder(self, x, feat_cache, feat_idx):
            return x[:, :4], feat_cache, feat_idx

        def conv1(self, x):
            return x

    x = torch.randn(2, 3, 5, 4, 4)
    scale = (torch.randn(2), torch.rand(2) + 0.1)
    torch.testing.assert_close(upstream(TinyVAE(), x, scale), encode_vae38(TinyVAE(), x, scale))


@pytest.mark.parametrize("variant,cls_name", [
    ("fastwam", "FastWAM"), ("fastwam_joint", "FastWAMJoint"),
    ("fastwam_idm", "FastWAMIDM"),
])
def test_action_inference_matches_upstream(variant, cls_name):
    def make(prefix):
        video, action = experts(prefix)
        mot = module(prefix, "mot").MoT({"video": video, "action": action}, False)
        vae = torch.nn.Module()
        vae.temporal_downsample_factor = 4
        vae.upsampling_factor = 8
        vae.model = SimpleNamespace(z_dim=4)
        model = getattr(module(prefix, variant), cls_name)(video, action, mot, vae, text_dim=12)
        model._encode_input_image_latents_tensor = lambda **kwargs: first_frame.clone()
        model._decode_latents = lambda latents, **kwargs: latents
        return model

    first_frame = torch.randn(1, 4, 1, 2, 2)
    reference, optimized = make(UP), make(OPT)
    optimized.load_state_dict(reference.state_dict(), strict=True)
    kwargs = dict(prompt=None, input_image=torch.zeros(1, 3, 16, 16),
                  action_horizon=4, context=torch.randn(1, 3, 12),
                  context_mask=torch.ones(1, 3, dtype=torch.bool),
                  num_inference_steps=2, seed=31)
    if variant in {"fastwam_idm", "fastwam_joint"}:
        kwargs["num_video_frames"] = 5
    actual = optimized.infer_action(**kwargs)["action"]
    expected = reference.infer_action(**kwargs)["action"]
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def test_idm_factory_keeps_configurable_probability():
    from turbo_physai.optimizations.models.fastwam.fastwam_idm import FastWAMIDM
    from turbo_physai.optimizations.models.fastwam.fastwam_joint import FastWAMJoint

    with patch.object(FastWAMJoint, "from_wan22_pretrained", return_value=SimpleNamespace()):
        model = FastWAMIDM.from_wan22_pretrained(video_cond_noise_prob=0.25)
        assert model.video_cond_noise_prob == 0.25
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        FastWAMIDM.from_wan22_pretrained(video_cond_noise_prob=2)


@pytest.mark.parametrize("variant,cls_name", [
    ("fastwam", "FastWAM"), ("fastwam_joint", "FastWAMJoint"),
    ("fastwam_idm", "FastWAMIDM"),
])
def test_legacy_factory_arguments_build_optimized_model(variant, cls_name):
    video, action = experts(OPT)
    base = module(OPT, "fastwam")
    components = SimpleNamespace(
        dit=video, vae=torch.nn.Identity(), text_encoder=None, tokenizer=None,
        dit_path="test", vae_path="test", text_encoder_path=None, tokenizer_path=None,
    )
    cls = getattr(module(OPT, variant), cls_name)
    with patch.object(base, "load_wan22_ti2v_5b_components", return_value=components), patch.object(
        base.ActionDiT, "from_pretrained", return_value=action
    ):
        kwargs = dict(device="cpu", torch_dtype=torch.float32,
                      video_dit_config={"text_dim": 12}, compile_training_denoise=False)
        if variant == "fastwam_idm":
            kwargs["video_cond_noise_prob"] = 0.3
        model = cls.from_wan22_pretrained(**kwargs)
        assert model.video_expert is video
        assert model.action_expert is action
        assert not getattr(model, "compile_training_denoise", False)
        assert isinstance(model.mot, module(OPT, "mot").MoT)


def test_packaged_config_applies_to_real_upstream_in_fresh_process():
    code = '''
        import turbo_physai
        from turbo_physai.optimizations.models.fastwam import catalog, loader, fastwam_idm
        report = turbo_physai.apply(model="fastwam")
        assert report.summary["applied"] == 4, report
        from fastwam.models.wan22.fastwam import FastWAM
        from fastwam.models.wan22.fastwam_joint import FastWAMJoint
        from fastwam.models.wan22.fastwam_idm import FastWAMIDM
        from fastwam.models.wan22.fastwam_optional_idm import FastWAMOptionalIDM
        assert issubclass(FastWAMJoint, FastWAM)
        assert issubclass(FastWAMIDM, FastWAMJoint)
        assert issubclass(FastWAMOptionalIDM, FastWAMIDM)
        assert FastWAMIDM is fastwam_idm.FastWAMIDM
        from fastwam.models.wan22.helpers.loader import load_wan22_ti2v_5b_components
        assert load_wan22_ti2v_5b_components is loader.load_wan22_ti2v_5b_components
        try:
            load_wan22_ti2v_5b_components(dit_config=None)
            raise AssertionError("expected ValueError for dit_config=None")
        except ValueError as exc:
            assert "dit_config" in str(exc)
        dit_entry = next(x for x in loader.WAN22_MODEL_REGISTRY if x["model_name"] == "wan_video_dit")
        from fastwam.models.wan22.wan_video_dit import WanVideoDiT
        assert dit_entry["model_class"] is WanVideoDiT
    '''
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(os.path.abspath(p) for p in sys.path if p)
    result = subprocess.run([sys.executable, "-c", textwrap.dedent(code)],
                            env=environment, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("distributed", [False, True])
def test_cli_bootstraps_fastwam_training_ranks(tmp_path, distributed):
    if distributed:
        import socket

        try:
            with socket.socket() as listener:
                listener.bind(("127.0.0.1", 0))
        except PermissionError:
            pytest.skip("torchrun rendezvous requires permission to open a local socket")
    probe = tmp_path / "probe.py"
    probe.write_text(textwrap.dedent('''
        import os
        from pathlib import Path
        from fastwam.models.wan22.fastwam import FastWAM
        from fastwam.models.wan22.helpers.loader import load_wan22_ti2v_5b_components
        from turbo_physai.optimizations.models.fastwam.fastwam import FastWAM as Optimized
        from turbo_physai.optimizations.models.fastwam import loader
        assert FastWAM is Optimized
        assert load_wan22_ti2v_5b_components is loader.load_wan22_ti2v_5b_components
        assert os.environ.get("TURBO_PHYSAI_ACCURACY_MODE") == "1"
        rank = os.environ.get("RANK", "0")
        Path(__file__).with_name("rank-" + rank).write_text("applied")
    '''))
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(os.path.abspath(p) for p in sys.path if p)
    command = [sys.executable, "-m", "turbo_physai.cli", "run",
               "--model", "fastwam", "--accuracy", "--log-report", "--disable-numa"]
    if distributed:
        command += [sys.executable, "-m", "torch.distributed.run", "--standalone",
                    "--nproc_per_node=2"]
    else:
        command += [sys.executable]
    result = subprocess.run(command + [str(probe)], env=environment,
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    for rank in range(2 if distributed else 1):
        assert (tmp_path / f"rank-{rank}").read_text() == "applied"


def tiny_inference_model(variant, cls_name):
    video, action = experts(OPT)
    mot = module(OPT, "mot").MoT({"video": video, "action": action}, False)
    vae = torch.nn.Module()
    vae.temporal_downsample_factor = 4
    vae.upsampling_factor = 8
    vae.model = SimpleNamespace(z_dim=4)
    model = getattr(module(OPT, variant), cls_name)(video, action, mot, vae, text_dim=12)
    model._encode_input_image_latents_tensor = lambda **kwargs: torch.zeros(1, 4, 1, 2, 2)
    return model


def inference_kwargs():
    return dict(prompt=None, input_image=torch.zeros(1, 3, 16, 16),
                action_horizon=4, context=torch.zeros(1, 3, 12),
                context_mask=torch.ones(1, 3, dtype=torch.bool),
                num_inference_steps=2, seed=31)


@pytest.mark.parametrize("variant,cls_name", [
    ("fastwam_idm", "FastWAMIDM"),
    ("fastwam_optional_idm", "FastWAMOptionalIDM"),
])
def test_idm_action_contract_and_decode_count(variant, cls_name):
    model = tiny_inference_model(variant, cls_name)
    kwargs = dict(inference_kwargs(), num_video_frames=5)
    with patch.object(model, "_decode_latents", return_value="decoded") as decode:
        action = model.infer_action(**kwargs)
        assert set(action) == {"action", "video_latents"}
        assert action["video_latents"].shape == (1, 4, 2, 2, 2)
        decode.assert_not_called()
        joint = model.infer_joint(**kwargs)
        assert set(joint) == {"action", "video"}
        assert joint["video"] == "decoded"
        decode.assert_called_once()
        torch.testing.assert_close(action["action"], joint["action"])
        torch.testing.assert_close(action["video_latents"], decode.call_args.args[0])


@pytest.mark.parametrize("variant,cls_name", [
    ("fastwam", "FastWAM"), ("fastwam_joint", "FastWAMJoint"),
    ("fastwam_idm", "FastWAMIDM"),
    ("fastwam_optional_idm", "FastWAMOptionalIDM"),
])
@pytest.mark.parametrize("entry", ["infer_action", "infer_joint"])
def test_inference_compile_flag_and_global_override(monkeypatch, variant, cls_name, entry):
    from turbo_physai.optimizations.models.fastwam.compile import compile_hotpath
    mot_cls = module(OPT, "mot").MoT
    for name in ("_mixed_attention", "_build_expert_attention_io", "_apply_post_with_optional_checkpoint"):
        original = getattr(mot_cls, name).__wrapped__
        monkeypatch.setattr(mot_cls, name, compile_hotpath(original, by_path=name != "_mixed_attention"))
    monkeypatch.setenv("TURBO_PHYSAI_DISABLE_TORCH_COMPILE", "0")
    model = tiny_inference_model(variant, cls_name)
    kwargs = inference_kwargs()
    if entry == "infer_joint" or variant != "fastwam":
        kwargs["num_video_frames"] = 5
    if entry == "infer_joint":
        kwargs["test_action_with_infer_action"] = False
    compiled_calls = []

    def compiler(fn, **options):
        def compiled(*args, **kwargs):
            compiled_calls.append(fn.__name__)
            return fn(*args, **kwargs)
        return compiled

    with patch.object(model, "_decode_latents", side_effect=lambda z, **kw: z), patch.object(
        torch, "compile", side_effect=compiler
    ) as compiler:
        eager_result = getattr(model, entry)(**kwargs, compile_action_infer=False)
        compiler.assert_not_called()
        compiled_result = getattr(model, entry)(**kwargs, compile_action_infer=True)
        assert compiler.call_count > 0
        calls = compiler.call_count
        getattr(model, entry)(**kwargs, compile_action_infer=True)
        assert compiler.call_count == calls
        executions = len(compiled_calls)
        assert executions > 0
        getattr(model, entry)(**kwargs, compile_action_infer=False)
        assert len(compiled_calls) == executions
        monkeypatch.setenv("TURBO_PHYSAI_DISABLE_TORCH_COMPILE", "1")
        getattr(model, entry)(**kwargs, compile_action_infer=True)
        assert len(compiled_calls) == executions
        assert compiler.call_count == calls
        torch.testing.assert_close(eager_result["action"], compiled_result["action"])


def test_vae38_fp32_tensor_scales_preserve_bf16():
    from turbo_physai.optimizations.models.fastwam.vae import encode_vae38

    class TinyVAE:
        z_dim = 2

        def clear_cache(self):
            self._enc_feat_map = []

        def encoder(self, x, feat_cache, feat_idx):
            return x[:, :4], feat_cache, feat_idx

        def conv1(self, x):
            return x

    x = torch.randn(2, 3, 5, 4, 4, dtype=torch.bfloat16)
    scale = [torch.randn(2, dtype=torch.float32), torch.rand(2, dtype=torch.float32)]
    actual = encode_vae38(TinyVAE(), x, scale)
    expected = module(UP, "wan_video_vae").VideoVAE38_.encode(TinyVAE(), x, scale)
    assert actual.dtype == torch.bfloat16
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("meta", [None, [], "invalid"])
def test_action_checkpoint_rejects_invalid_meta(tmp_path, meta):
    action = experts(OPT)[1]
    config = dict(hidden_dim=16, ffn_dim=32, text_dim=12, freq_dim=8,
                  eps=1e-6, num_heads=2, attn_head_dim=12, num_layers=1, action_dim=3)
    path = tmp_path / "action.pt"
    payload = {} if meta is None else {"meta": meta}
    torch.save(payload, path)
    with pytest.raises(ValueError, match="meta.*must be a dict"):
        type(action).from_pretrained(config, str(path), device="cpu", torch_dtype=torch.float32)


@pytest.mark.parametrize("kind", ["core", "fastwam"])
def test_to_updates_cached_device_and_dtype(kind):
    if kind == "core":
        model = module(OPT, "wan22").Wan22Core(
            torch.nn.Linear(2, 2), torch.nn.Identity(), None, None)
    else:
        model = tiny_inference_model("fastwam", "FastWAM")
    # Tensor overload also carries both device and dtype. Meta permits checking
    # a real device transition on CPU-only CI without allocating accelerator RAM.
    model.to(torch.empty(0, device="meta", dtype=torch.bfloat16))
    assert model.device == torch.device("meta")
    assert model.torch_dtype == torch.bfloat16
    assert next(model.parameters()).device == model.device
    model.to(dtype=torch.float32)
    assert model.device == torch.device("meta")
    assert model.torch_dtype == torch.float32


def test_single_frame_with_action_fails_before_encoding():
    core = module(OPT, "wan22").Wan22Core(
        torch.nn.Identity(), torch.nn.Identity(), None, None)
    with patch.object(core, "_encode_video_latents") as encode:
        with pytest.raises(ValueError, match="more than one frame"):
            core.build_inputs(dict(video=torch.zeros(1, 3, 1, 16, 16),
                                   prompt="test", action=torch.zeros(1, 4, 3)))
        encode.assert_not_called()


@pytest.mark.parametrize("kind", ["core", "fastwam"])
def test_checkpoint_weight_only_roundtrip(tmp_path, kind):
    if kind == "core":
        model = module(OPT, "wan22").Wan22Core(
            torch.nn.Linear(2, 2), torch.nn.Identity(), None, None)
    else:
        model = tiny_inference_model("fastwam", "FastWAM")
    optimizer = torch.optim.Adam(model.parameters())
    path = tmp_path / f"{kind}_checkpoint.pt"
    model.save_checkpoint(path, optimizer=optimizer, step=3)
    with patch.object(torch, "load", wraps=torch.load) as load:
        payload = model.load_checkpoint(path, optimizer=optimizer)
    assert payload["step"] == 3
    assert load.call_args.kwargs["weights_only"] is True


def test_wan_video_dit_validate_forward_inputs_raises_value_error():
    dit, _ = experts(OPT)
    dit.action_conditioned = True
    dit.action_dim = 3
    dit.train()
    latents = torch.zeros(2, 4, 2, 4, 4)
    context = torch.zeros(2, 3, 12)
    with pytest.raises(ValueError, match="Action input is required"):
        dit._validate_forward_inputs(
            latents, torch.ones(2), context, None, action=None
        )
    with pytest.raises(ValueError, match="timestep length must match batch_size"):
        dit._validate_forward_inputs(
            latents, torch.ones(1), context, None, action=torch.zeros(2, 4, 3)
        )


@pytest.mark.parametrize("with_mask", [False, True])
def test_video_loss_requires_a_remaining_latent_step(with_mask):
    model = tiny_inference_model("fastwam", "FastWAM")
    latent = torch.ones(1, 4, 1, 2, 2)
    mask = torch.zeros(1, 1, dtype=torch.bool) if with_mask else None
    empty = latent[:, :, 1:]
    with pytest.raises(ValueError, match="at least one latent step"):
        model._compute_video_loss_per_sample(empty, empty, mask, include_initial_video_step=False)
    loss = model._compute_video_loss_per_sample(latent, torch.zeros_like(latent), mask,
                                                include_initial_video_step=True)
    torch.testing.assert_close(loss, torch.ones(1))


def test_infer_accepts_upstream_evaluation_kwargs():
    import inspect

    upstream = inspect.signature(module(UP, "fastwam").FastWAM.infer)
    optimized = inspect.signature(module(OPT, "fastwam").FastWAM.infer)
    assert list(optimized.parameters) == list(upstream.parameters)
    model = tiny_inference_model("fastwam", "FastWAM")
    kwargs = dict(inference_kwargs(), num_frames=5, action=torch.zeros(4, 3),
                  proprio=None, text_cfg_scale=1.0, tiled=False)
    with patch.object(model, "_decode_latents", return_value="decoded"):
        default = model.infer(**kwargs)
        explicit = model.infer(**kwargs, action_cfg_scale=1.0)
    assert default["video"] == explicit["video"] == "decoded"
    torch.testing.assert_close(default["action"], explicit["action"])


def test_infer_rejects_unsupported_action_cfg_scale():
    model = tiny_inference_model("fastwam", "FastWAM")
    with pytest.raises(ValueError, match="action_cfg_scale"):
        model.infer(prompt=None, input_image=torch.zeros(1, 3, 16, 16),
                    num_frames=5, action_cfg_scale=2.0)


@pytest.mark.parametrize("chunk", [2, 4, 8, 16])
@pytest.mark.parametrize("as_list", [True, False])
def test_vae_chunks_and_tail(chunk, as_list):
    videos = torch.randn(17, 3, 5, 4, 4)
    calls = []

    def single(x, device):
        calls.append(len(x))
        return x[:, :2, ::4]

    vae = SimpleNamespace(single_encode=single, encode_batch_size=chunk)
    actual = module(OPT, "vae").encode_videos(vae, list(videos) if as_list else videos, "cpu")
    assert calls == [chunk] * (17 // chunk) + [1]
    torch.testing.assert_close(actual, videos[:, :2, ::4], rtol=0, atol=0)


def test_vae_layout_and_channel_time_order():
    upstream = module(UP, "wan_video_vae")
    optimized = module(OPT, "vae")
    conv = upstream.CausalConv3d(4, 8, 3, padding=1)
    x = torch.randn(4, 4, 2, 8, 8).contiguous(memory_format=torch.channels_last_3d)
    cache = torch.randn_like(x)
    torch.testing.assert_close(optimized.causal_conv(conv, x, cache), conv(x, cache))
    pool = upstream.AvgDown3D(4, 8, 2, 2)
    forward = optimized.wrap_avg_down(type(pool).forward, {})
    with torch.no_grad():
        torch.testing.assert_close(forward(pool, x), pool(x))
    x.requires_grad_()
    forward(pool, x).sum().backward()
    torch.testing.assert_close(x.grad, torch.full_like(x, 0.25))


def test_collation_and_metric_gather():
    trainer = module(OPT, "trainer")
    samples = [{"context_mask": torch.ones(2, dtype=torch.bool)} for _ in range(2)]
    assert trainer._collate_training_batch(samples)["context_all_valid"] is True
    samples[0]["context_mask"][1] = False
    assert trainer._collate_training_batch(samples)["context_all_valid"] is False
    obj = SimpleNamespace(accelerator=SimpleNamespace(gather=lambda x: torch.cat([x, x + 2])))
    values = trainer.Wan22Trainer._gather_train_metrics(obj, torch.tensor(2.), {"b": 3., "a": 1.}, 4.)
    assert values == (3., 5., {"a": 2., "b": 4.})


def test_async_parameter_gather_fence():
    from unittest.mock import Mock
    gather = module(OPT, "async_param_gather").AsyncParameterGather
    controller = gather.__new__(gather)
    controller._dist = Mock()
    controller._dist.get_world_size.return_value = 2
    controller._dist.get_rank.return_value = 1
    controller._queued = None
    controller._inflight = []
    output = torch.empty(8)
    parts = output.chunk(2)
    controller._defer([output], [parts], ["group"], 1, 8)
    launch = controller._dist.all_gather_into_tensor
    launch.assert_not_called()
    controller.start()
    launch.assert_called_once_with(output, parts[1], group="group", async_op=True)
    launch.return_value.wait.assert_not_called()
    controller.wait()
    controller.wait()
    launch.return_value.wait.assert_called_once()


def test_video_repeated_timestamps_and_pixel_dtype():
    select = module(OPT, "video")._select_video_frames
    frames = torch.randint(256, (3, 3, 8, 8), dtype=torch.uint8)
    args = (frames, [0., .1, .2], [.1, .2, .2], .01, "video", "pyav", False)
    expected = frames[[1, 2, 2]]
    assert torch.equal(select(*args, True), expected)
    assert torch.equal(select(*args, False), expected.float() / 255)


def test_standalone_experts_use_optimized_blocks_and_flash_attention():
    opt_dit = module(OPT, "wan_video_dit")
    up_dit = module(UP, "wan_video_dit")
    up_action = module(UP, "action_dit")
    orig_dit_block = up_dit.DiTBlock
    orig_self_attn = up_dit.SelfAttention
    orig_cross_attn = up_dit.CrossAttention
    orig_action_block = up_action.DiTBlock

    video, action = experts(OPT)
    assert up_dit.DiTBlock is orig_dit_block
    assert up_dit.SelfAttention is orig_self_attn
    assert up_dit.CrossAttention is orig_cross_attn
    assert up_action.DiTBlock is orig_action_block

    for expert in (video, action):
        block = expert.blocks[0]
        assert isinstance(block, opt_dit.DiTBlock)
        assert isinstance(block.self_attn, opt_dit.SelfAttention)
        assert isinstance(block.cross_attn, opt_dit.CrossAttention)

    with patch.object(opt_dit, "flash_attention", wraps=opt_dit.flash_attention) as fa:
        video(torch.randn(1, 4, 2, 4, 4), torch.ones(1), torch.randn(1, 3, 12), fuse_vae_embedding_in_latents=True)
        assert fa.call_count == 2  # self-attn + cross-attn
        fa.reset_mock()
        action(torch.randn(1, 4, 3), torch.ones(1), torch.randn(1, 3, 12))
        assert fa.call_count == 2


def test_loader_validates_dit_config_and_restores_upstream_bindings():
    opt_loader = module(OPT, "loader")
    up_loader = importlib.import_module(f"{UP}.helpers.loader")
    opt_dit = module(OPT, "wan_video_dit")
    orig_dit = up_loader.WanVideoDiT
    orig_registry = up_loader.WAN22_MODEL_REGISTRY

    valid = dict(
        hidden_dim=16, ffn_dim=32, text_dim=12, freq_dim=8, eps=1e-6,
        num_heads=2, attn_head_dim=12, num_layers=1, in_dim=4, out_dim=4,
        patch_size=(1, 2, 2), has_image_input=False,
    )
    opt_loader._validate_dit_config(valid)
    with pytest.raises(ValueError, match="Unknown keys"):
        opt_loader._validate_dit_config({**valid, "nonexistent_flag": True})

    def fail_loader(*args, **kwargs):
        assert up_loader.WanVideoDiT is opt_dit.WanVideoDiT
        assert up_loader.WAN22_MODEL_REGISTRY is opt_loader.WAN22_MODEL_REGISTRY
        raise RuntimeError("simulated load error")

    with patch.object(opt_loader, "_UPSTREAM_LOAD_COMPONENTS", side_effect=fail_loader):
        with pytest.raises(RuntimeError, match="simulated load error"):
            opt_loader.load_wan22_ti2v_5b_components(dit_config=valid)
    assert up_loader.WanVideoDiT is orig_dit
    assert up_loader.WAN22_MODEL_REGISTRY is orig_registry


def test_select_video_frames_raises_value_error_outside_tolerance():
    select = module(OPT, "video")._select_video_frames
    frames = torch.randint(256, (2, 3, 8, 8), dtype=torch.uint8)
    with pytest.raises(ValueError, match="Video timestamps outside tolerance"):
        select(frames, [0.0, 0.1], [0.5], 0.01, "video", "pyav", False, True)


@pytest.mark.parametrize("variant,cls_name", [("fastwam", "FastWAM"), ("fastwam_idm", "FastWAMIDM")])
def test_infer_rejects_batched_context_for_single_image(variant, cls_name):
    model = tiny_inference_model(variant, cls_name)
    kwargs = dict(
        inference_kwargs(),
        context=torch.zeros(2, 3, 12),
        context_mask=torch.ones(2, 3, dtype=torch.bool),
    )
    if variant == "fastwam_idm":
        kwargs["num_video_frames"] = 5
    with pytest.raises(ValueError, match=r"\[1,L,D\]/\[1,L\]"):
        model.infer_action(**kwargs)


@pytest.mark.parametrize("kind", ["core", "fastwam"])
def test_load_checkpoint_warns_on_mismatched_keys(tmp_path, kind):
    if kind == "core":
        mod = module(OPT, "wan22")
        model = mod.Wan22Core(torch.nn.Linear(2, 2), torch.nn.Identity(), None, None)
        payload = {"dit": {"unexpected_param": torch.zeros(1)}}
    else:
        mod = module(OPT, "fastwam")
        model = tiny_inference_model("fastwam", "FastWAM")
        payload = {"mot": {"unexpected_param": torch.zeros(1)}}
    path = tmp_path / f"{kind}_mismatch.pt"
    torch.save(payload, path)
    with patch.object(mod.logger, "warning") as warn:
        model.load_checkpoint(path)
    assert any("mismatched keys" in str(call.args[0]) for call in warn.call_args_list)


def test_trainer_rejects_empty_dataset_and_empty_loader():
    trainer_cls = module(OPT, "trainer").Wan22Trainer

    def make(dataset, loader):
        obj = trainer_cls.__new__(trainer_cls)
        obj._set_dit_only_train_mode = lambda: None
        obj._wait_for_pending_parameters = lambda: None
        obj.max_steps = 1
        obj.global_step = 0
        obj.epoch = 0
        obj.batch_in_epoch = 0
        obj.cfg = {}
        obj.model = SimpleNamespace(training_loss=lambda s: None)
        obj.train_dataset = dataset
        obj.train_loader = loader
        obj.train_sampler = SimpleNamespace(clear_resume_batch_offset=lambda: None)
        return obj

    with pytest.raises(ValueError, match="train_dataset.*empty"):
        make([], [])._train()
    with pytest.raises(ValueError, match="yielded no batches"):
        make([1], [])._train()
