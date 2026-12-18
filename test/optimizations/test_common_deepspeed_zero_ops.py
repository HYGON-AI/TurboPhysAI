# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for shared DeepSpeed ZeRO lightweight optimization groups."""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import pytest

torch = pytest.importorskip("torch")

from turbo_physai.engine.config.loader import OptimizationConfigCatalog  # noqa: E402
from turbo_physai.optimizations.common.deepspeed import zero  # noqa: E402
from turbo_physai.optimizations.common.deepspeed.catalog import (  # noqa: E402
    ZERO_FAST_FLATTEN_DENSE_TENSORS,
    ZERO_FAST_GRAD_NORM,
    ZERO_FAST_OVERFLOW,
)


def test_is_grad_accum_boundary_handles_bool_and_callable():
    assert zero.is_grad_accum_boundary(NS(is_gradient_accumulation_boundary=True))
    assert not zero.is_grad_accum_boundary(NS(is_gradient_accumulation_boundary=False))
    assert zero.is_grad_accum_boundary(NS(is_gradient_accumulation_boundary=lambda: True))
    assert not zero.is_grad_accum_boundary(
        NS(is_gradient_accumulation_boundary=lambda: False)
    )


def test_wait_bucket_copy_streams_waits_all_streams():
    waited = []
    target = NS(wait_stream=lambda s: waited.append(s))
    bucket = NS(copy_streams=["s1", "s2"])
    zero.wait_bucket_copy_streams(bucket, target, "prod")
    assert waited == ["s1", "s2", "prod"]

    waited.clear()
    zero.wait_bucket_copy_streams(NS(), target, "prod")
    assert waited == ["prod"]


def test_zero_norm_rank_filter_padding_and_nonfinite(monkeypatch):
    fake_utils = types.ModuleType("deepspeed.runtime.utils")
    fake_utils.is_model_parallel_parameter = lambda p: getattr(p, "mp", False)
    monkeypatch.setitem(sys.modules, "deepspeed.runtime.utils", fake_utils)

    opt = NS(
        device="cpu",
        model_parallel_rank=0,
        dp_process_group="dp",
        overflow=False,
        _model_parallel_all_reduce=Mock(),
    )
    norm = zero.fast_get_grad_norm_direct_wrapper(Mock(return_value="native"), {})
    params = [
        NS(),
        NS(mp=True),
        NS(ds_pipe_replicated=True),
        NS(pipe_replicated=True),
        NS(),
    ]
    grads = [torch.tensor([v]) for v in (3.0, 4.0, 6.0, 7.0)] + [None]

    with patch("torch.distributed.all_reduce") as reduce_fn:
        assert norm(opt, grads, params).item() == pytest.approx(5.0)
        opt.model_parallel_rank = 1
        assert norm(opt, grads, params).item() == pytest.approx(4.0)
        assert norm(opt, [], []).item() == 0.0

        # Parameter alignment padding between real gradients must not shift pairing.
        opt.model_parallel_rank = 0
        pad = torch.zeros(2)
        pad._zero_padding = True
        aligned_grads = [torch.tensor([3.0]), pad, torch.tensor([4.0])]
        assert norm(opt, aligned_grads, [NS(), NS()]).item() == pytest.approx(5.0)

        # Non-finite norms return -1.0 even when overflow flag is False.
        for bad in (float("nan"), float("inf"), float("-inf")):
            out = norm(opt, [torch.tensor([bad]), torch.tensor([1.0])], [NS(), NS()])
            assert out.item() == -1.0

        assert reduce_fn.call_count == opt._model_parallel_all_reduce.call_count == 7
        assert norm(opt, grads, params, norm_type=1) == "native"
        opt.cpu_offload = True
        assert norm(opt, grads, params) == "native"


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
    assert zero.install_fast_overflow(opt) is True
    assert zero.install_fast_overflow(opt) is True  # idempotent
    assert opt.has_overflow_partitioned_grads_serial().item() is False

    opt.averaged_gradients = [[torch.tensor([1.0, float("inf")], dtype=torch.bfloat16)]]
    assert opt.has_overflow_partitioned_grads_serial().item() is True

    opt.averaged_gradients = [[torch.tensor([1.0, float("nan")], dtype=torch.float32)]]
    assert opt.has_overflow_partitioned_grads_serial().item() is True

    peeked_calls = []

    class FakeOverlap:
        def peek_overflow(self, grads):
            peeked_calls.append(grads)
            return torch.tensor(True)

    opt._turbo_norm_overlap = FakeOverlap()
    opt.averaged_gradients = [[torch.tensor([1.0, 2.0], dtype=torch.bfloat16)]]
    assert opt.has_overflow_partitioned_grads_serial().item() is True
    assert len(peeked_calls) == 1

    orig_called = []
    wrapped = zero.fast_has_overflow_partitioned_grads_wrapper(
        lambda self: (orig_called.append(1) or torch.tensor([False])), {}
    )
    wrapped(NS(cpu_offload=True, partition_gradients=True))
    assert len(orig_called) == 1
    opt.cpu_offload = False
    opt.partition_gradients = True
    assert wrapped(opt).item() is True
    assert len(orig_called) == 1


def test_deepspeed_fast_flatten_idempotency_and_catalog():
    fallback = Mock(wraps=torch._utils._flatten_dense_tensors)
    flatten = zero.fast_flatten_dense_tensors_wrapper(fallback, {})
    assert zero.fast_flatten_dense_tensors_wrapper(flatten, {}) is flatten
    x = torch.arange(4.0).view(2, 2)
    torch.testing.assert_close(flatten([x]), x.view(-1))
    fallback.assert_not_called()

    assert ZERO_FAST_FLATTEN_DENSE_TENSORS.group_id == "deepspeed.zero.fast_flatten_dense_tensors"
    assert ZERO_FAST_GRAD_NORM.group_id == "deepspeed.zero.fast_grad_norm"
    assert ZERO_FAST_OVERFLOW.group_id == "deepspeed.zero.fast_overflow"

    cfg = OptimizationConfigCatalog.from_builtin_files().get("framework.deepspeed.hcu")
    assert [g.id for g in cfg.optimization_groups] == [
        "deepspeed.zero.fast_flatten_dense_tensors",
        "deepspeed.zero.fast_grad_norm",
        "deepspeed.zero.fast_overflow",
    ]
