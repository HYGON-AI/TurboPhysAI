"""CPU correctness and dispatch checks for Spirit v1.8 optimizations."""

import sys
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

torch = pytest.importorskip("torch")

from turbo_physai.optimizations.models.spirit_v18 import (
    expert_compile as expert,
    gradient_checkpoint,
    patch_conv,
    timestep_modulation,
    vision_position,
)


@pytest.fixture(autouse=True)
def fixed_inputs():
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(42)
        yield


def _check_gradients(actual, expected, inputs):
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    grad = torch.randn_like(expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual, inputs, grad),
        torch.autograd.grad(expected, inputs, grad),
        rtol=1e-5, atol=1e-6,
    )


def test_patch_projection(monkeypatch):
    proj = torch.nn.Conv3d(3, 8, (2, 4, 4)).double()
    embed = SimpleNamespace(
        training=True, temporal_patch_size=2, patch_size=4, in_channels=3, embed_dim=8, proj=proj,
    )
    monkeypatch.setattr(torch.version, "__hcu_version__", "test", raising=False)
    assert patch_conv.supports_patch_conv(embed, SimpleNamespace(device=torch.device("cuda")))
    x = torch.randn(5, 96, dtype=torch.float64, requires_grad=True)
    assert not patch_conv.supports_patch_conv(embed, x)
    expected = proj(x.view(-1, 3, 2, 4, 4)).view(-1, 8)
    _check_gradients(patch_conv.forward(embed, x), expected, (x, *proj.parameters()))


@pytest.mark.parametrize("finish", [False, True], ids=["ada_rms_norm", "action_expert_finish"])
def test_packed_timestep_modulation(finish):
    norm = torch.nn.RMSNorm(8, eps=1e-6)
    proj = torch.nn.Linear(8, 16)
    hidden = torch.randn(1, 6, 8, requires_grad=True)
    time = torch.randn(2, 8, requires_grad=True)
    # Compare per-sample projection with explicit expansion to three tokens per sample.
    first, second = proj(torch.nn.functional.silu(time.repeat_interleave(3, dim=0))).chunk(2, dim=-1)
    if finish:
        layer = SimpleNamespace(norm_out=norm, proj_out=proj)
        actual = timestep_modulation.action_expert_finish(layer, hidden, time, packed=True)
        shift, scale = first, second
    else:
        layer = SimpleNamespace(norm=norm, linear=proj)
        actual = timestep_modulation.ada_rms_norm_forward(layer, hidden, time, packed=True)
        scale, shift = first, second
    expected = norm(hidden) * (1 + scale) + shift
    _check_gradients(actual, expected, (hidden, time, *norm.parameters(), *proj.parameters()))


def test_expert_compile_switch_and_dispatch(monkeypatch):
    monkeypatch.setattr(torch.version, "__hcu_version__", "test", raising=False)
    monkeypatch.setitem(sys.modules, "model.packed_training", SimpleNamespace(PackedAttention=SimpleNamespace))
    layer, suffix = SimpleNamespace(training=True), SimpleNamespace(is_cuda=True)
    args = (layer, None, None, suffix, None, None, SimpleNamespace(), None)
    original = Mock(return_value="eager")
    compile_fn = Mock(return_value=Mock(return_value="compiled"))
    monkeypatch.setattr(torch, "compile", compile_fn)

    monkeypatch.setenv("TURBO_PHYSAI_DISABLE_TORCH_COMPILE", "1")
    assert expert.compile_branch(original, {}) is original
    assert not expert.use_packed_forward(*args)
    assert not expert.no_state_tokens(None, None, None, None, 0)
    assert not expert.use_compiled_project(layer, suffix, None, None, packed=True)
    assert not expert.use_compiled_finish(layer, suffix, None, None, None, packed=True)
    compile_fn.assert_not_called()

    monkeypatch.delenv("TURBO_PHYSAI_DISABLE_TORCH_COMPILE")
    assert expert.use_packed_forward(*args)
    assert expert.no_state_tokens(None, None, None, None, 0)
    assert not expert.no_state_tokens(None, None, None, None, 1)
    assert not expert.use_compiled_project(layer, suffix, None, None, packed=False)
    assert expert.use_compiled_project(layer, suffix, None, None, packed=True)
    assert expert.use_compiled_finish(layer, suffix, None, None, None, packed=True)
    branch = expert.compile_branch(original, {})
    for _ in range(2):
        assert branch(layer, suffix, None, None, True) == "compiled"
    compile_fn.assert_called_once_with(
        original, backend="inductor", fullgraph=True, dynamic=False,
        options={"emulate_precision_casts": True},
    )


def test_packed_joint_kv_order_and_gradients():
    def attend(module, q, k, v, q_lengths, k_lengths, causal=False):
        return q if causal else k + 2 * v

    packed = SimpleNamespace(lengths=(2, 1), device="cpu", attend=attend)
    prefix = tuple(torch.randn(1, 2, 3, 4, requires_grad=True) for _ in range(3))
    suffix = tuple(torch.randn(1, 2, 4, 4, requires_grad=True) for _ in range(3))
    _, actual = expert.packed_joint(packed, None, prefix, suffix, num_state_tokens=0)

    def interleave(p, s):
        return torch.cat((p[:, :, :2], s[:, :, :2], p[:, :, 2:], s[:, :, 2:]), dim=2)

    expected = interleave(prefix[1], suffix[1]) + 2 * interleave(prefix[2], suffix[2])
    _check_gradients(actual, expected, prefix[1:] + suffix[1:])


def test_only_language_layer_recomputes(monkeypatch):
    calls = []

    def language(hidden_states, **kwargs):
        calls.append("language")
        return hidden_states.sin()

    def joint(layer, hidden, suffix, *args):
        calls.append("joint")
        return hidden, (suffix + hidden.mean()).tanh()

    helpers = SimpleNamespace(
        PackedAttention=lambda valid: SimpleNamespace(lengths=[2, 1], kwargs=lambda *args: {}),
        suffix_positions=lambda positions, valid, size: positions,
        attention_mask=lambda *args, **kwargs: None,
    )
    monkeypatch.setitem(sys.modules, "model.modeling_spirit", helpers)
    embeddings = torch.randn(4, 3, requires_grad=True)
    actions = torch.randn(2, 2, 3, requires_grad=True)
    valid = torch.tensor([[True, True], [True, False]])
    prefix = dict(
        input_ids=torch.arange(4).view(2, 2), attention_mask=valid,
        position_ids=torch.zeros(3, 2, 2), pixel_values=None, image_grid_thw=torch.ones(1, 3),
    )
    policy = SimpleNamespace(
        training=True, gradient_checkpointing=True, packed_training=True, layer_offset=1,
        config=SimpleNamespace(use_state=False, horizon=2),
        vlm=SimpleNamespace(
            language_model=SimpleNamespace(layers=[language, object()], rotary_emb=lambda *args: ()),
            get_input_embeddings=lambda: embeddings.__getitem__,
            get_image_features=lambda *args: ([torch.empty(0, 3)], []),
            get_placeholder_mask=lambda ids, **kwargs: (torch.zeros_like(ids, dtype=torch.bool)[..., None], None),
        ),
        expert=SimpleNamespace(layers=[joint], timestep=lambda t: t, finish=lambda x, *args: x),
        embed_suffix=lambda state, x: x, action_out_proj=lambda x: x,
    )
    args = (policy, torch.zeros(2, 1), actions, None, prefix)
    assert gradient_checkpoint.use_joint_activations(*args)
    assert not gradient_checkpoint.use_joint_activations(*args, cache=[])
    actual = gradient_checkpoint.velocity(*args)
    hidden = embeddings[valid.flatten()]
    expected = (actions + hidden.sin().mean()).tanh()
    _check_gradients(actual, expected, (embeddings, actions))
    assert calls == ["language", "joint", "language"]


def test_fsdp2_adamw_matches_native():
    dist = pytest.importorskip("torch.distributed")
    dtensor = pytest.importorskip("torch.distributed.tensor")
    from turbo_physai.optimizations.models.spirit_v18 import local_adamw

    if not dist.is_gloo_available() or dist.is_initialized():
        pytest.skip("requires an isolated Gloo process group")
    dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    try:
        mesh = dist.init_device_mesh("cpu", (1,))
        ref = torch.nn.Parameter(torch.randn(4, 2))
        policy = torch.nn.Module()
        shard = dtensor.DTensor.from_local(ref.detach().clone(), mesh, [dtensor.Shard(0)])
        policy.weight = torch.nn.Parameter(shard)
        args = SimpleNamespace(
            lr=1e-3, lr_backbone=1e-4, lr_other=2e-3, optimizer_betas=(0.9, 0.95),
            optimizer_eps=1e-8, weight_decay=0.01, schedule_steps=None, steps=10,
            decay_phase_ratio=0.1, warmup_steps=0, lr_min_ratio=0.1,
        )
        assert not local_adamw.use_fsdp2(policy, args, fsdp2=False)
        assert local_adamw.use_fsdp2(policy, args, fsdp2=True)
        opt, scheduler = local_adamw.make_optimizer(policy, args, fsdp2=True)
        assert scheduler.optimizer is opt
        native = torch.optim.AdamW([ref], lr=args.lr_other, betas=args.optimizer_betas, fused=True)
        for magnitude in (1.0, -0.25):
            policy.weight.grad = torch.full_like(policy.weight, magnitude)
            ref.grad = torch.full_like(ref, magnitude)
            with patch.object(torch, "_fused_adamw_", wraps=torch._fused_adamw_) as fused:
                opt.step()
            assert type(fused.call_args.args[0][0]) is torch.Tensor
            native.step()
            torch.testing.assert_close(policy.weight.to_local(), ref, rtol=0, atol=0)
            for key in ("exp_avg", "exp_avg_sq"):
                moment = opt.state[policy.weight][key]
                torch.testing.assert_close(moment.to_local(), native.state[ref][key], rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


def test_vision_compile_and_position_cache(monkeypatch):
    qwen = pytest.importorskip("transformers.models.qwen3_vl.modeling_qwen3_vl")
    from turbo_physai.optimizations.models.spirit_v18 import vision_compile as vision

    wrappers = (
        (qwen.Qwen3VLVisionModel, vision.wrap_visual),
        (qwen.Qwen3VLVisionBlock, vision.wrap_block),
        (qwen.Qwen3VLVisionAttention, vision.wrap_attention),
    )
    monkeypatch.setenv("TURBO_PHYSAI_DISABLE_TORCH_COMPILE", "1")
    for cls, factory in wrappers:
        assert factory(cls.forward, {}) is cls.forward

    cfg = qwen.Qwen3VLVisionConfig(
        depth=2, hidden_size=32, intermediate_size=64, num_heads=4, out_hidden_size=32,
        patch_size=2, temporal_patch_size=2, spatial_merge_size=2, deepstack_visual_indexes=[],
    )
    cfg._attn_implementation = "eager"
    reference = qwen.Qwen3VLVisionModel(cfg).train()
    reference.config._attn_implementation = "flash_attention_2"
    model = deepcopy(reference)
    cache = model._spirit_position_cache = vision_position.VisionPositionCache(model)

    def attention(module, q, k, v, **kwargs):
        return (q + k * v).transpose(1, 2), None

    monkeypatch.setattr(qwen, "ALL_ATTENTION_FUNCTIONS", {"flash_attention_2": attention})
    monkeypatch.setattr(vision, "lazy_import_flash_attention", lambda _: None)
    compile_fn = Mock(side_effect=lambda fn, **kwargs: fn)
    monkeypatch.setattr(torch, "compile", compile_fn)
    monkeypatch.setenv("TURBO_PHYSAI_DISABLE_TORCH_COMPILE", "0")
    block_forward = qwen.Qwen3VLVisionBlock.forward
    for cls, factory in wrappers:
        monkeypatch.setattr(cls, "forward", factory(cls.forward, {}))
    for name, factory in (
        ("fast_pos_embed_interpolate", vision_position.wrap_interpolate),
        ("rot_pos_emb", vision_position.wrap_rotary),
    ):
        monkeypatch.setattr(type(model), name, factory(getattr(type(model), name), {}))

    grid = torch.tensor([[1, 4, 6]] * 2)
    pixels = torch.randn(48, 24)
    expected, _ = reference(pixels, grid)
    compile_fn.assert_not_called()
    with patch.object(cache, "_build", wraps=cache._build) as build, cache.for_batch(grid):
        actual, _ = model(pixels, grid)
        build.assert_called_once()
    assert cache.uniform_layout is None
    compile_fn.assert_called_once_with(
        block_forward, backend="inductor", fullgraph=True, dynamic=False,
        options={"emulate_precision_casts": True},
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actual.sum().backward()
    expected.sum().backward()
    for name, param in model.named_parameters():
        assert param.grad is not None
        torch.testing.assert_close(param.grad, reference.get_parameter(name).grad, rtol=0, atol=0)
