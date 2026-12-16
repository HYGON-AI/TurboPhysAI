# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Shared training primitives and model-specific dispatch policies."""

import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import pytest
import torch

from turbo_physai.optimizations.common.deepspeed import zero
from turbo_physai.optimizations.common.pytorch import optim
from turbo_physai.optimizations.models.kairos32 import dit_ops
from turbo_physai.optimizations.models.lingbot_va.rotary import rotary_real


def test_adamw_eligibility_and_fallbacks(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    factory = optim.adamw_fused_wrapper(lambda *a, **kw: (a, kw), {})

    # CPU parameters fall back without fused=True, while preserving iterator contents.
    cpu_iter = iter([torch.ones(1)])
    args, kw = factory(cpu_iter, lr=1e-4)
    assert kw == {"lr": 1e-4}
    assert len(args[0]) == 1

    # Simulated GPU floating-point parameters enable fused=True across flat and grouped inputs.
    gpu_p = torch.ones(2)
    int_p = torch.ones(2, dtype=torch.int64)
    monkeypatch.setattr(
        optim,
        "_is_gpu_float_param",
        lambda p: isinstance(p[1] if isinstance(p, tuple) else p, torch.Tensor)
        and torch.is_floating_point(p[1] if isinstance(p, tuple) else p)
        and (p[1] if isinstance(p, tuple) else p) is gpu_p,
    )
    _, kw_flat = factory(iter([gpu_p]), lr=1e-4)
    assert kw_flat == {"lr": 1e-4, "fused": True}
    _, kw_named = factory(params=iter([("w", gpu_p)]))
    assert kw_named["fused"] is True and len(kw_named["params"]) == 1
    _, kw_grouped = factory([{"params": iter([gpu_p]), "lr": 1e-3}])
    assert kw_grouped == {"fused": True}

    # Mixed integer or per-group overrides fall back cleanly.
    _, kw_int = factory([gpu_p, int_p])
    assert "fused" not in kw_int
    for bad_group in (
        {"params": [gpu_p], "foreach": True},
        {"params": [gpu_p], "fused": False},
        {"params": [gpu_p], "differentiable": True},
    ):
        _, kw_g = factory([bad_group])
        assert "fused" not in kw_g

    # Explicit constructor kwargs and disabled option are always respected.
    for explicit in ({"fused": False}, {"foreach": True}, {"foreach": False}, {"differentiable": True}):
        _, kw_e = factory([gpu_p], **explicit)
        assert kw_e == explicit

    disabled = optim.adamw_fused_wrapper(lambda *a, **kw: (a, kw), {"fused": False})
    assert disabled([gpu_p])[1] == {}

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert factory([gpu_p])[1] == {}


def test_flatten_dense_tensors_paths_and_gradients(monkeypatch):
    fallback = Mock(wraps=torch._utils._flatten_dense_tensors)
    flatten = optim.fast_flatten_dense_tensors_wrapper(fallback, {})
    # Idempotency check prevents double-wrapping across pytorch and deepspeed groups.
    assert optim.fast_flatten_dense_tensors_wrapper(flatten, {}) is flatten

    x = torch.arange(4.0).view(2, 2)
    torch.testing.assert_close(flatten([x]), x.view(-1))
    fallback.assert_not_called()

    # CPU multi-tensor falls back to original implementation.
    torch.testing.assert_close(flatten([x, torch.tensor([4.0, 5.0])]), torch.arange(6.0))
    assert fallback.call_count == 1

    # Exercise the narrow().copy_() fast path on non-contiguous and empty tensors.
    fallback.reset_mock()
    non_contig = torch.arange(6.0).view(2, 3).t()
    assert not non_contig.is_contiguous()
    empty_t = torch.empty(0, 3, dtype=torch.float32)
    tail = torch.tensor([10.0, 11.0, 12.0])
    tensors = [non_contig, empty_t, tail]

    if torch.cuda.is_available():
        dev_tensors = [t.cuda() for t in tensors]
        out = flatten(dev_tensors)
        ref = torch._utils._flatten_dense_tensors(dev_tensors)
        fallback.assert_not_called()
        torch.testing.assert_close(out, ref)
        assert out.device == ref.device and out.dtype == ref.dtype

        # Autograd parity when gradients are required.
        grad_inputs = [
            t.detach().clone().cuda().requires_grad_(True) for t in tensors
        ]
        grad_out = flatten(grad_inputs)
        grad_ref = torch._utils._flatten_dense_tensors(grad_inputs)
        torch.testing.assert_close(grad_out, grad_ref)
        assert grad_out.requires_grad == grad_ref.requires_grad
        upstream = torch.arange(grad_ref.numel(), device="cuda", dtype=torch.float32)
        for ga, gb in zip(
            torch.autograd.grad(grad_out, grad_inputs, upstream),
            torch.autograd.grad(grad_ref, grad_inputs, upstream),
        ):
            torch.testing.assert_close(ga, gb)
    else:
        # Simulate device.type == "cuda" on CPU-only CI to verify narrow().copy_().
        class _FakeCudaDevice:
            type = "cuda"

            def __eq__(self, other):
                return isinstance(other, _FakeCudaDevice)

        fake_dev = _FakeCudaDevice()
        real_empty = torch.empty

        class _ProxyTensor:
            def __init__(self, inner):
                self._inner = inner
                self.device = fake_dev
                self.dtype = inner.dtype
                self.requires_grad = inner.requires_grad

            def numel(self):
                return self._inner.numel()

            def contiguous(self):
                return self._inner.contiguous()

        monkeypatch.setattr(
            torch,
            "empty",
            lambda *shape, dtype=None, device=None, **kw: real_empty(
                *shape,
                dtype=dtype,
                device="cpu" if isinstance(device, _FakeCudaDevice) else device,
                **kw,
            ),
        )
        proxies = [_ProxyTensor(t) for t in tensors]
        out = flatten(proxies)
        ref = torch._utils._flatten_dense_tensors(tensors)
        fallback.assert_not_called()
        torch.testing.assert_close(out, ref)

        # Autograd parity when tensors require grad.
        grad_inputs = [t.detach().clone().requires_grad_(True) for t in tensors]
        grad_out = flatten(grad_inputs)
        grad_ref = torch._utils._flatten_dense_tensors(grad_inputs)
        torch.testing.assert_close(grad_out, grad_ref)
        upstream = torch.arange(grad_ref.numel(), dtype=torch.float32)
        for ga, gb in zip(
            torch.autograd.grad(grad_out, grad_inputs, upstream),
            torch.autograd.grad(grad_ref, grad_inputs, upstream),
        ):
            torch.testing.assert_close(ga, gb)


def test_shared_framework_bindings():
    from turbo_physai.engine.config.loader import OptimizationConfigCatalog
    from turbo_physai.optimizations.common.deepspeed.catalog import (
        ZERO_FAST_FLATTEN_DENSE_TENSORS,
        ZERO_FAST_GRAD_NORM,
    )
    from turbo_physai.optimizations.common.pytorch.catalog import (
        FAST_FLATTEN_DENSE_TENSORS,
        FUSED_ADAMW as public_adamw,
    )
    from turbo_physai.optimizations.models.openvla.catalog import FUSED_ADAMW as openvla

    a, b = public_adamw.specs[0], openvla.specs[0]
    assert public_adamw.group_id == "pytorch.fused_adamw"
    assert a.target == b.target == "torch.optim.AdamW"
    assert a.replacement == b.replacement == f"{optim.__name__}.adamw_fused_wrapper"
    assert not a.aliases and b.aliases == ("prismatic.training.strategies.fsdp.AdamW",)
    assert FAST_FLATTEN_DENSE_TENSORS.group_id == "pytorch.fast_flatten_dense_tensors"
    assert ZERO_FAST_FLATTEN_DENSE_TENSORS.group_id == "deepspeed.zero.fast_flatten_dense_tensors"
    assert ZERO_FAST_GRAD_NORM.group_id == "deepspeed.zero.fast_grad_norm"

    builtin = OptimizationConfigCatalog.from_builtin_files()
    pytorch_cfg = builtin.get("framework.pytorch.hcu")
    ds_cfg = builtin.get("framework.deepspeed.hcu")
    kairos_cfg = builtin.get("model.kairos32.base.hcu")
    assert [g.id for g in pytorch_cfg.optimization_groups] == [
        "pytorch.fused_adamw",
        "pytorch.fast_flatten_dense_tensors",
    ]
    assert [g.id for g in ds_cfg.optimization_groups] == [
        "deepspeed.zero.fast_flatten_dense_tensors",
        "deepspeed.zero.fast_grad_norm",
    ]
    kairos_groups = {g.id: g for g in kairos_cfg.optimization_groups}
    for gid in (
        "pytorch.fused_adamw",
        "pytorch.fast_flatten_dense_tensors",
        "deepspeed.zero.fast_flatten_dense_tensors",
        "deepspeed.zero.fast_grad_norm",
    ):
        assert gid in kairos_groups
    assert "kairos32.optim.fused_adamw" not in kairos_groups
    assert "kairos32.compat.inductor_cache" not in kairos_groups
    assert "turbo_physai.optimizations.common.pytorch.catalog" in kairos_cfg.optimization_modules
    assert "turbo_physai.optimizations.common.deepspeed.catalog" in kairos_cfg.optimization_modules


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16])
def test_rotary_values_and_gradients(dtype):
    torch.manual_seed(42)
    x = torch.randn(2, 5, 3, 8, dtype=dtype, requires_grad=True)
    angles = torch.randn(5, 1, 4, dtype=torch.float64)
    freqs = torch.polar(torch.ones_like(angles), angles)
    pairs = torch.view_as_complex(x.double().unflatten(-1, (4, 2)))
    ref = torch.view_as_real(pairs * freqs).flatten(-2).to(dtype)
    flat = x.flatten(-2)
    grad = torch.randn_like(x)
    ref_grad = torch.autograd.grad(ref, x, grad)[0]
    for actual in (
        rotary_real(x, freqs),
        dit_ops.rope_apply_real(flat, freqs, 3),
        dit_ops.rope_apply_real(flat, torch.view_as_real(freqs), 3),
        dit_ops.rope_apply_for3d_real(flat, 3, freqs, 3),
    ):
        y = actual.reshape_as(x)
        tol = 0.016 if dtype == torch.bfloat16 else 1e-5
        torch.testing.assert_close(y, ref, atol=tol, rtol=1e-5)
        torch.testing.assert_close(
            torch.autograd.grad(y, x, grad)[0], ref_grad, atol=tol, rtol=1e-5
        )


def test_zero_norm_rank_filter_padding_and_nonfinite(monkeypatch):
    utils = NS(is_model_parallel_parameter=lambda p: getattr(p, "mp", False))
    monkeypatch.setitem(sys.modules, "deepspeed.runtime.utils", utils)
    opt = NS(
        device="cpu",
        model_parallel_rank=0,
        dp_process_group="dp",
        overflow=False,
        _model_parallel_all_reduce=Mock(),
    )
    norm = zero.fast_get_grad_norm_direct_wrapper(Mock(return_value="native"), {})
    params = [NS(), NS(mp=True), NS(ds_pipe_replicated=True), NS(pipe_replicated=True), NS()]
    grads = [torch.tensor([v]) for v in (3.0, 4.0, 6.0, 7.0)] + [None]
    with patch("torch.distributed.all_reduce") as reduce:
        assert norm(opt, grads, params).item() == 5
        opt.model_parallel_rank = 1
        assert norm(opt, grads, params).item() == 4
        assert norm(opt, [], []).item() == 0

        # Parameter alignment padding between real gradients must not shift pairing.
        opt.model_parallel_rank = 0
        pad = torch.zeros(2)
        pad._zero_padding = True
        aligned_grads = [torch.tensor([3.0]), pad, torch.tensor([4.0])]
        assert norm(opt, aligned_grads, [NS(), NS()]).item() == 5

        # Non-finite norms return -1.0 even when overflow flag is False.
        for bad in (float("nan"), float("inf"), float("-inf")):
            out = norm(opt, [torch.tensor([bad]), torch.tensor([1.0])], [NS(), NS()])
            assert out.item() == -1.0

        assert reduce.call_count == opt._model_parallel_all_reduce.call_count == 7
        assert norm(opt, grads, params, norm_type=1) == "native"
        opt.cpu_offload = True
        assert norm(opt, grads, params) == "native"
