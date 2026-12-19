# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for the shared PyTorch fast_flatten_dense_tensors optimization."""

from __future__ import annotations

from unittest.mock import Mock

import pytest

torch = pytest.importorskip("torch")

from turbo_physai.engine.config.loader import OptimizationConfigCatalog  # noqa: E402
from turbo_physai.optimizations.common.pytorch import optim  # noqa: E402
from turbo_physai.optimizations.common.pytorch.catalog import (  # noqa: E402
    FAST_FLATTEN_DENSE_TENSORS,
)


def test_flatten_dense_tensors_paths_and_gradients(monkeypatch):
    fallback = Mock(wraps=torch._utils._flatten_dense_tensors)
    flatten = optim.fast_flatten_dense_tensors_wrapper(fallback, {})
    # Idempotency check prevents double-wrapping across PyTorch and DeepSpeed groups.
    assert optim.fast_flatten_dense_tensors_wrapper(flatten, {}) is flatten

    x = torch.arange(4.0).view(2, 2)
    # Single-tensor input delegates directly to original to preserve native semantics.
    out_single = flatten([x])
    torch.testing.assert_close(out_single, x.view(-1))
    assert out_single.untyped_storage().data_ptr() == x.untyped_storage().data_ptr()
    assert fallback.call_count == 1

    # CPU multi-tensor falls back to original implementation.
    torch.testing.assert_close(
        flatten([x, torch.tensor([4.0, 5.0])]), torch.arange(6.0)
    )
    assert fallback.call_count == 2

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


def test_fast_flatten_catalog_and_config():
    assert FAST_FLATTEN_DENSE_TENSORS.group_id == "pytorch.fast_flatten_dense_tensors"
    spec = FAST_FLATTEN_DENSE_TENSORS.specs[0]
    assert spec.target == "torch._utils._flatten_dense_tensors"
    assert spec.replacement == f"{optim.__name__}.fast_flatten_dense_tensors_wrapper"

    cfg = OptimizationConfigCatalog.from_builtin_files().get("framework.pytorch.hcu")
    assert [g.id for g in cfg.optimization_groups] == [
        "pytorch.fast_flatten_dense_tensors"
    ]
