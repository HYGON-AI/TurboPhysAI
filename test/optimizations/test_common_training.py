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


@pytest.mark.parametrize("cuda_only,available", [(True, True), (True, False), (False, False)])
def test_adamw_policy_and_iterator(monkeypatch, cuda_only, available):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: available)
    params = iter([torch.ones(1)])
    factory = optim.adamw_fused_wrapper(lambda params, **kw: (params, kw), {"cuda_only": cuda_only})
    defaults = {"fused": True} if available or not cuda_only else {}
    assert factory(params) == (params, defaults)
    for kwargs in ({"fused": False}, {"foreach": True}, {"differentiable": True}):
        assert factory(params, **kwargs) == (params, kwargs)
    assert len(list(params)) == 1


def test_flatten_single_and_cpu_fallback():
    fallback = Mock(wraps=torch._utils._flatten_dense_tensors)
    flatten = optim.fast_flatten_dense_tensors_wrapper(fallback, {})
    x = torch.arange(4.0).view(2, 2)
    torch.testing.assert_close(flatten([x]), x.view(-1))
    fallback.assert_not_called()
    torch.testing.assert_close(flatten([x, torch.tensor([4.0, 5.0])]), torch.arange(6.0))
    fallback.assert_called_once()


def test_shared_adamw_bindings():
    from turbo_physai.optimizations.models.kairos32.catalog import FUSED_ADAMW as kairos
    from turbo_physai.optimizations.models.openvla.catalog import FUSED_ADAMW as openvla

    a, b = kairos.specs[0], openvla.specs[0]
    assert a.target == b.target == "torch.optim.AdamW"
    assert a.replacement == b.replacement == f"{optim.__name__}.adamw_fused_wrapper"
    assert not a.aliases and b.aliases == ("prismatic.training.strategies.fsdp.AdamW",)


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


def test_zero_norm_rank_filter_and_fallback(monkeypatch):
    utils = NS(is_model_parallel_parameter=lambda p: getattr(p, "mp", False))
    monkeypatch.setitem(sys.modules, "deepspeed.runtime.utils", utils)
    opt = NS(
        device="cpu",
        model_parallel_rank=0,
        dp_process_group="dp",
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
        assert reduce.call_count == opt._model_parallel_all_reduce.call_count == 3
        assert norm(opt, grads, params, norm_type=1) == "native"
        opt.cpu_offload = True
        assert norm(opt, grads, params) == "native"
