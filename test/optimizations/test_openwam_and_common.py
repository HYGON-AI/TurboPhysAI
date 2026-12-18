# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for shared common/ helpers and OpenWAM DTK 26.10 adaptations."""

from __future__ import annotations

from collections import defaultdict
import contextlib
from pathlib import Path
import sys
import types

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")

from turbo_physai.engine.config.generation_record import (  # noqa: E402
    verify_generated,
)
from turbo_physai.optimizations.common.deepspeed import (  # noqa: E402
    zero as common_zero,
    zero_norm as common_zero_norm,
)
from turbo_physai.optimizations.common.pytorch import (  # noqa: E402
    memory_format as common_mf,
    optim as common_optim,
    rotary as common_rotary,
)
from turbo_physai.optimizations.models.openwam import (  # noqa: E402
    attention,
    cache_vae_latents,
    compile_disabled,
    configure_zero,
    host_async,
    latent_cache,
    pointwise,
    sac,
    settings,
)

OPENWAM_DIR = (
    Path(__file__).resolve().parents[2]
    / "turbo_physai"
    / "optimizations"
    / "models"
    / "openwam"
)


# ---------------------------------------------------------------------------
# common/deepspeed/zero.py
# ---------------------------------------------------------------------------


def test_is_grad_accum_boundary_handles_bool_and_callable():
    assert common_zero.is_grad_accum_boundary(
        types.SimpleNamespace(is_gradient_accumulation_boundary=True)
    )
    assert not common_zero.is_grad_accum_boundary(
        types.SimpleNamespace(is_gradient_accumulation_boundary=False)
    )
    assert common_zero.is_grad_accum_boundary(
        types.SimpleNamespace(is_gradient_accumulation_boundary=lambda: True)
    )
    assert not common_zero.is_grad_accum_boundary(
        types.SimpleNamespace(is_gradient_accumulation_boundary=lambda: False)
    )


def test_selected_gradients_filters_zero_padding_and_replicated(monkeypatch):
    fake_utils = types.ModuleType("deepspeed.runtime.utils")
    fake_utils.is_model_parallel_parameter = lambda p: getattr(p, "_mp", False)
    fake_runtime = types.ModuleType("deepspeed.runtime")
    fake_runtime.utils = fake_utils
    fake_ds = types.ModuleType("deepspeed")
    fake_ds.runtime = fake_runtime
    monkeypatch.setitem(sys.modules, "deepspeed", fake_ds)
    monkeypatch.setitem(sys.modules, "deepspeed.runtime", fake_runtime)
    monkeypatch.setitem(sys.modules, "deepspeed.runtime.utils", fake_utils)

    p0 = torch.nn.Parameter(torch.randn(4))
    p1 = torch.nn.Parameter(torch.randn(4))
    p1.ds_pipe_replicated = True
    p2 = torch.nn.Parameter(torch.randn(4))

    g_pad = torch.zeros(4)
    g_pad._zero_padding = True
    g0 = torch.ones(4)
    g1 = torch.full((4,), 2.0)
    g2 = torch.full((4,), 3.0)

    opt = types.SimpleNamespace(model_parallel_rank=0)
    selected = common_zero.selected_gradients(opt, [g_pad, g0, g1, g2], [p0, p1, p2])
    assert len(selected) == 2
    torch.testing.assert_close(selected[0], g0)
    torch.testing.assert_close(selected[1], g2)


def test_wait_bucket_copy_streams_waits_all_streams():
    waited = []

    class FakeStream:
        def __init__(self, name):
            self.name = name

        def wait_stream(self, other):
            waited.append(other.name)

    s1, s2, producer = FakeStream("s1"), FakeStream("s2"), FakeStream("prod")
    target = FakeStream("target")
    bucket = types.SimpleNamespace(copy_streams={s1, s2})
    common_zero.wait_bucket_copy_streams(bucket, target, producer)
    assert set(waited) == {"s1", "s2", "prod"}

    waited.clear()
    bucket_no_cs = types.SimpleNamespace()
    common_zero.wait_bucket_copy_streams(bucket_no_cs, target, producer)
    assert waited == ["prod"]


def test_install_fast_overflow_detects_finite_inf_nan_and_uses_peek():
    class FakeZeroOpt:
        def __init__(self, grads):
            self.device = torch.device("cpu")
            self.bit16_groups = [[torch.zeros(4)]]
            self.averaged_gradients = [grads]

        def has_overflow_partitioned_grads_serial(self):
            raise AssertionError("original serial loop should be replaced")

        def _has_inf_or_nan(self, tensor):
            return torch.tensor(~torch.isfinite(tensor).all())

    opt = FakeZeroOpt([torch.tensor([1.0, 2.0], dtype=torch.bfloat16)])
    assert common_zero.install_fast_overflow(opt) is True
    assert common_zero.install_fast_overflow(opt) is True  # idempotent
    assert opt.has_overflow_partitioned_grads_serial().item() is False

    opt.averaged_gradients = [[torch.tensor([1.0, float("inf")], dtype=torch.bfloat16)]]
    assert opt.has_overflow_partitioned_grads_serial().item() is True

    opt.averaged_gradients = [[torch.tensor([1.0, float("nan")], dtype=torch.float32)]]
    assert opt.has_overflow_partitioned_grads_serial().item() is True

    # NormOverlap peek_overflow short-circuits without scanning gradients
    peeked_calls = []

    class FakeOverlap:
        def peek_overflow(self, grads):
            peeked_calls.append(grads)
            return torch.tensor(True)

    opt._turbo_norm_overlap = FakeOverlap()
    opt.averaged_gradients = [[torch.tensor([1.0, 2.0], dtype=torch.bfloat16)]]
    assert opt.has_overflow_partitioned_grads_serial().item() is True
    assert len(peeked_calls) == 1

    # Class-level wrapper delegates to original on CPU offload or ZeRO-1
    orig_called = []
    wrapped = common_zero.fast_has_overflow_partitioned_grads_wrapper(
        lambda self: (orig_called.append(1) or torch.tensor([False])), {}
    )
    opt_offload = types.SimpleNamespace(cpu_offload=True, partition_gradients=True)
    wrapped(opt_offload)
    assert len(orig_called) == 1
    opt.cpu_offload = False
    opt.partition_gradients = True
    assert wrapped(opt).item() is True
    assert len(orig_called) == 1


# ---------------------------------------------------------------------------
# common/pytorch/{rotary,memory_format,optim}.py
# ---------------------------------------------------------------------------


def test_rotate_complex_real_matches_complex_reference():
    torch.manual_seed(0)
    x = torch.randn(2, 5, 4, 16, dtype=torch.bfloat16)
    angles = torch.randn(1, 5, 1, 8, dtype=torch.float64)
    freqs = torch.polar(torch.ones_like(angles), angles)

    actual = common_rotary.rotate_complex_real(x, freqs)
    ref_c = torch.view_as_complex(x.to(torch.float64).reshape(*x.shape[:-1], -1, 2))
    expected = torch.view_as_real(ref_c * freqs).flatten(-2).to(x.dtype)
    assert torch.equal(actual, expected)


def test_memory_format_helpers_convert_4d_5d_and_conv_weights():
    t4 = torch.randn(2, 3, 4, 4)
    t5 = torch.randn(2, 3, 2, 4, 4)
    t3 = torch.randn(2, 4, 8)
    assert common_mf.to_channels_last(t4, force=True).is_contiguous(
        memory_format=torch.channels_last
    )
    assert common_mf.to_channels_last(t5, force=True).is_contiguous(
        memory_format=torch.channels_last_3d
    )
    assert common_mf.to_channels_last(t3, force=True) is t3

    module = torch.nn.Sequential(
        torch.nn.Conv2d(3, 4, 3),
        torch.nn.Conv3d(4, 4, 3),
    )
    c2, c3 = common_mf.apply_channels_last_conv_weights(module, force=True)
    assert (c2, c3) == (1, 1)
    assert module[0].weight.is_contiguous(memory_format=torch.channels_last)
    assert module[1].weight.is_contiguous(memory_format=torch.channels_last_3d)


def test_convert_adamw_to_fused_validates_and_strips_decoupled_weight_decay():
    p = torch.nn.Parameter(torch.randn(4))
    sgd = torch.optim.SGD([p], lr=1e-3)
    with pytest.raises(TypeError, match="native torch.optim.AdamW"):
        common_optim.convert_adamw_to_fused(sgd)

    adamw = torch.optim.AdamW([p], lr=1e-3)
    adamw.defaults["decoupled_weight_decay"] = True
    fused = common_optim.convert_adamw_to_fused(adamw)
    assert type(fused) is torch.optim.AdamW
    assert fused.defaults["fused"] is True
    assert fused.defaults["foreach"] is False
    assert fused.param_groups[0]["fused"] is True
    assert fused.param_groups[0]["foreach"] is False


# ---------------------------------------------------------------------------
# OpenWAM DTK 26.10 / PyTorch 2.13 / DeepSpeed 0.19.7 fixes
# ---------------------------------------------------------------------------


def test_sac_replay_preserves_func_counter_across_regions_and_resets_per_scope():
    class FakePyTorch213CachedMode:
        def __init__(self):
            self.func_counter = defaultdict(int)

        def __enter__(self):
            # PyTorch 2.13 clears func_counter on every __enter__
            self.func_counter.clear()
            return self

        def __exit__(self, *exc):
            return False

    inner = FakePyTorch213CachedMode()
    replay = sac._ReplayRegionMode(inner)

    with sac._checkpoint_scope(replay, "replay", None):
        with replay:
            inner.func_counter["aten.mm.default"] += 2
        assert inner.func_counter["aten.mm.default"] == 2
        with replay:
            assert inner.func_counter["aten.mm.default"] == 2
            inner.func_counter["aten.mm.default"] += 1
        assert inner.func_counter["aten.mm.default"] == 3

    # A new replay scope starts from a fresh counter.
    with sac._checkpoint_scope(replay, "replay", None):
        assert len(inner.func_counter) == 0


def test_norm_overlap_peek_overflow_and_callable_boundary():
    opt = types.SimpleNamespace(
        model_parallel_rank=0,
        is_gradient_accumulation_boundary=lambda: True,
    )
    overlap = common_zero_norm.NormOverlap(opt)
    grads = [torch.ones(4)]
    params = [torch.nn.Parameter(torch.ones(4))]
    fake_event = types.SimpleNamespace(record=lambda s: None)
    overlap.pending[id(grads)] = (
        id(grads),
        id(params),
        torch.tensor(4.0),
        torch.tensor(False),  # non-finite
        fake_event,
        True,  # complete
    )
    peeked = overlap.peek_overflow(grads)
    assert peeked is not None
    assert peeked.item() is True
    # peek_overflow must NOT consume pending entry
    assert id(grads) in overlap.pending

    # Incomplete coverage returns None so caller falls back to full scan
    overlap.pending[id(grads)] = (
        id(grads),
        id(params),
        torch.tensor(4.0),
        torch.tensor(True),
        fake_event,
        False,
    )
    assert overlap.peek_overflow(grads) is None


def test_lagged_metrics_gather_aside_stream_order_and_keepalive(monkeypatch):
    events = []
    recorded_streams = []

    class FakeStream:
        def __init__(self, device=None, name="side"):
            self.device = device
            self.name = name

        def wait_stream(self, other):
            events.append(("wait_stream", other.name))

    class FakeEvent:
        def record(self, stream=None):
            events.append(("event_record", getattr(stream, "name", None)))

        def synchronize(self):
            events.append(("event_sync",))

    class FakeWork:
        def wait(self):
            events.append(("work_wait",))

    producer = FakeStream(name="producer")
    side = FakeStream(name="side")
    active_stream = [producer]

    @contextlib.contextmanager
    def fake_stream_ctx(s):
        prev = active_stream[0]
        active_stream[0] = s
        try:
            yield
        finally:
            active_stream[0] = prev

    def fake_all_gather_into_tensor(out, inp, async_op=False):
        events.append(("all_gather", active_stream[0].name, async_op))
        out.copy_(inp.unsqueeze(0).expand_as(out))
        return FakeWork()

    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: active_stream[0])
    monkeypatch.setattr(torch.cuda, "Stream", lambda device=None: side)
    monkeypatch.setattr(torch.cuda, "stream", fake_stream_ctx)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    monkeypatch.setattr(
        torch.distributed, "all_gather_into_tensor", fake_all_gather_into_tensor
    )
    monkeypatch.setattr(
        torch.Tensor,
        "record_stream",
        lambda self, s: recorded_streams.append(s.name),
    )

    lm = host_async.LaggedMetrics(accelerator=None)
    values = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32)
    host = torch.empty_like(values)
    event = FakeEvent()

    keepalive = lm._gather_aside(values, host, event)
    assert events == [
        ("wait_stream", "producer"),
        ("all_gather", "side", True),
        ("work_wait",),
        ("event_record", "side"),
    ]
    assert recorded_streams == ["side"]
    assert len(keepalive) == 4
    torch.testing.assert_close(host, values)


def test_hip_fa2_head_dim_safe_guard(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", "6.2.0", raising=False)
    for safe_d in (32, 64, 96, 128, 192, 224, 256):
        assert attention.hip_fa2_head_dim_safe(safe_d) is True
    for bad_d in (97, 104, 112, 120, 225, 232, 240, 248):
        assert attention.hip_fa2_head_dim_safe(bad_d) is False

    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    assert attention.hip_fa2_head_dim_safe(104) is True


def test_vae_normalize_rsqrt_matches_reference_and_handles_zeros(monkeypatch):
    monkeypatch.setattr(
        settings,
        "_values",
        {
            "vae_rms_rsqrt": True,
            "vae_pointwise_compile": False,
            "global_compile": False,
        },
    )
    torch.manual_seed(0)
    x = torch.randn(2, 16, 2, 4, 4, dtype=torch.bfloat16)
    gamma = torch.randn(16, 1, 1, 1, dtype=torch.bfloat16)
    bias = torch.randn(16, 1, 1, 1, dtype=torch.bfloat16)
    scale = 4.0

    out = pointwise.vae_normalize(x, gamma, bias, dim=1, scale=scale, apply_silu=False)
    ref = torch.nn.functional.normalize(x, dim=1) * scale * gamma + bias
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)

    out_silu = pointwise.vae_normalize(
        x, gamma, bias, dim=1, scale=scale, apply_silu=True
    )
    torch.testing.assert_close(
        out_silu, torch.nn.functional.silu(out), atol=1e-3, rtol=1e-3
    )

    zeros = torch.zeros_like(x)
    out_zero = pointwise.vae_normalize(zeros, gamma, bias, dim=1, scale=scale)
    assert torch.isfinite(out_zero).all()


def test_latent_cache_dtype_guards(tmp_path):
    path = tmp_path / "ep0.npy"
    with pytest.raises(ValueError, match="empty"):
        cache_vae_latents._write(str(path), [])
    with pytest.raises(ValueError, match="bfloat16"):
        cache_vae_latents._write(str(path), [torch.zeros(2, 3, dtype=torch.float32)])

    # Valid BF16 write + read round-trip
    row0 = torch.randn(2, 3, dtype=torch.bfloat16)
    cache_vae_latents._write(str(path), [row0])
    reader = types.SimpleNamespace(
        _episode_files=["ep0.hdf5"],
        window_stride=1,
    )
    store = latent_cache.EpisodeLatents(str(tmp_path), reader, store_key="")
    loaded = store(0, 0)
    assert loaded.dtype == torch.bfloat16
    assert torch.equal(loaded, row0)

    # Corrupt float32 .npy fails fast on read
    bad_path = tmp_path / "bad.npy"
    np.save(bad_path, np.zeros((1, 2, 3), dtype=np.float32))
    bad_reader = types.SimpleNamespace(_episode_files=["bad.hdf5"], window_stride=1)
    bad_store = latent_cache.EpisodeLatents(str(tmp_path), bad_reader, store_key="")
    with pytest.raises(ValueError, match="int16"):
        bad_store(0, 0)


def test_configure_zero_bucket_size_and_overflow_validation(monkeypatch):
    monkeypatch.setattr(
        settings,
        "_values",
        {
            "zero_scaled_pack": False,
            "zero_norm_overlap": False,
            "zero_reduce_scatter": False,
            "zero_overflow_fast": True,
            "zero_overlap": True,
            "zero_reduce_bucket_size": 200_000_000,
            "online_encode": False,
            "deferred_gather": False,
            "host_async": False,
        },
    )
    cfg = {"zero_optimization": {"stage": 2}}
    configure_zero(cfg)
    assert cfg["zero_optimization"]["reduce_bucket_size"] == 200_000_000

    # Explicit caller reduce_bucket_size is preserved
    explicit = {"zero_optimization": {"stage": 2, "reduce_bucket_size": 50_000_000}}
    configure_zero(explicit)
    assert explicit["zero_optimization"]["reduce_bucket_size"] == 50_000_000

    with pytest.raises(ValueError, match="ZeRO-2"):
        configure_zero({"zero_optimization": {"stage": 1}})


def test_disable_torch_compile_env_switch(monkeypatch):
    monkeypatch.delenv("TURBO_PHYSAI_DISABLE_TORCH_COMPILE", raising=False)
    assert compile_disabled() is False
    monkeypatch.setenv("TURBO_PHYSAI_DISABLE_TORCH_COMPILE", "1")
    assert compile_disabled() is True

    called = []
    monkeypatch.setattr(torch, "compile", lambda *a, **kw: called.append(1))
    monkeypatch.setattr(
        settings,
        "_values",
        {
            "fa2_mask_fused": True,
            "pointwise_compile": True,
            "vae_pointwise_compile": True,
            "vae_rms_rsqrt": False,
            "global_compile": False,
        },
    )
    out = attention._mask_nonempty(torch.ones(2, 3, 4), torch.tensor([True, False]))
    assert out[1].abs().sum().item() == 0.0
    assert not called


def test_openwam_configs_pruned_and_dtk2610_compliant():
    assert not (OPENWAM_DIR / "linear_bias2d.py").exists()
    assert not (OPENWAM_DIR / "configs" / "runtime.optimized.yaml").exists()
    assert not (OPENWAM_DIR / "configs" / "runtime.online.yaml").exists()
    assert not (OPENWAM_DIR / "configs" / "provenance.json").exists()
    assert "linear_bias2d" not in settings.GROUP_DEFAULTS["openwam.compute"]

    env = yaml.safe_load(
        (OPENWAM_DIR / "configs" / "runtime.yaml").read_text(encoding="utf-8")
    )["environment"]["set"]
    assert "PYTORCH_CUDA_ALLOC_CONF" not in env
    assert "TORCHINDUCTOR_COORDINATE_DESCENT_TUNING" not in env
    assert env["PYTORCH_ALLOC_CONF"] == "garbage_collection_threshold:0.8"
    assert env["GPU_MAX_HW_QUEUES"] == "16"
    assert env["MIOPEN_FIND_MODE"] == "3"
    assert env["NCCL_PASS_SM"] == "1"
    assert env["TORCH_BLAS_PREFER_HIPBLASLT"] == "0"

    for name in (
        "optimization.yaml",
        "optimization.cached.yaml",
        "optimization.cache-build.yaml",
    ):
        verify_generated(OPENWAM_DIR / "configs" / name)
