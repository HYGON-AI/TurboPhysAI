# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Shared training primitives and model-specific dispatch policies."""

import sys
import types
import unittest
from unittest import mock

import torch

from turbo_physai.optimizations.common.deepspeed import zero
from turbo_physai.optimizations.common.pytorch import optim
from turbo_physai.optimizations.models.kairos32.dit_ops import rope_apply_real
from turbo_physai.optimizations.models.lingbot_va.rotary import rotary_real


class CommonTrainingTest(unittest.TestCase):
    def test_fused_adamw_defaults_fused_when_cuda_available(self):
        captured = {}

        def _fake_adamw(params, **kwargs):
            captured.clear()
            captured["params"] = params
            captured.update(kwargs)
            return "opt"

        factory = optim.adamw_fused_wrapper(_fake_adamw, {"cuda_only": True})
        with mock.patch("torch.cuda.is_available", return_value=True):
            factory([], lr=1e-4)
            self.assertIs(captured["fused"], True)
            factory([], lr=1e-4, fused=False)
            self.assertIs(captured["fused"], False)
        with mock.patch("torch.cuda.is_available", return_value=False):
            factory([], lr=1e-4)
            self.assertNotIn("fused", captured)

    def test_flatten_single_and_cpu_fallback(self):
        fallback_calls = []

        def _orig_flatten(tensors):
            fallback_calls.append(len(tensors))
            return (
                torch.cat([t.contiguous().view(-1) for t in tensors])
                if tensors
                else torch.empty(0)
            )

        wrapped_flatten = optim.fast_flatten_dense_tensors_wrapper(_orig_flatten, {})
        t1 = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        t2 = torch.tensor([5.0, 6.0])
        self.assertTrue(torch.equal(wrapped_flatten([t1]), t1.view(-1)))
        self.assertTrue(
            torch.equal(
                wrapped_flatten([t1, t2]), torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
            )
        )
        self.assertEqual(len(fallback_calls), 1)

    def test_adamw_preserves_optimizer_choices_and_parameter_iterators(self):
        params = iter([torch.ones(1)])
        factory = optim.adamw_fused_wrapper(lambda params, **kw: (params, kw), {})
        with mock.patch("torch.cuda.is_available", return_value=False):
            self.assertEqual(factory(params), (params, {"fused": True}))
            for kwargs in (
                {"fused": False},
                {"foreach": True},
                {"differentiable": True},
            ):
                self.assertEqual(factory(params, **kwargs), (params, kwargs))
            self.assertEqual(len(list(params)), 1)

    def test_catalogs_share_adamw_with_independent_bindings(self):
        from turbo_physai.optimizations.models.kairos32.catalog import (
            FUSED_ADAMW as kairos,
        )
        from turbo_physai.optimizations.models.openvla.catalog import (
            FUSED_ADAMW as openvla,
        )

        first, second = kairos.specs[0], openvla.specs[0]
        self.assertEqual(first.target, "torch.optim.AdamW")
        self.assertEqual(first.replacement, second.replacement)
        self.assertEqual(first.replacement, f"{optim.__name__}.adamw_fused_wrapper")
        self.assertFalse(first.aliases)
        self.assertEqual(second.aliases, ("prismatic.training.strategies.fsdp.AdamW",))

    def test_rotary_preserves_head_layout_precision_and_gradient(self):
        torch.manual_seed(42)
        for dtype in (torch.float32, torch.float64, torch.bfloat16):
            x = torch.randn(2, 5, 3, 8, dtype=dtype, requires_grad=True)
            freqs = torch.polar(
                torch.ones(5, 1, 4, dtype=torch.float64),
                torch.randn(5, 1, 4, dtype=torch.float64),
            )
            pairs = torch.view_as_complex(x.double().reshape(2, 5, 3, 4, 2))
            ref = torch.view_as_real(pairs * freqs).flatten(-2).to(dtype)
            actual = rotary_real(x, freqs)
            torch.testing.assert_close(actual, ref)
            torch.testing.assert_close(
                torch.autograd.grad(actual.sum(), x)[0],
                torch.autograd.grad(ref.sum(), x)[0],
            )
            flat = x.flatten(-2)
            torch.testing.assert_close(
                rope_apply_real(flat, freqs, 3),
                rotary_real(x.float(), freqs.cfloat()).flatten(-2).to(dtype),
                atol=1e-5 if dtype != torch.bfloat16 else 0.016,
                rtol=1e-5,
            )

    def test_zero_norm_rank_filter_and_fallback(self):
        original = mock.Mock(return_value="native")
        norm = zero.fast_get_grad_norm_direct_wrapper(original, {})
        opt = types.SimpleNamespace(
            device="cpu",
            model_parallel_rank=0,
            dp_process_group="dp",
            _model_parallel_all_reduce=mock.Mock(),
        )
        params = [
            types.SimpleNamespace(**flags)
            for flags in (
                {},
                {"mp": True},
                {"ds_pipe_replicated": True},
                {"pipe_replicated": True},
                {},
            )
        ]
        grads = [torch.tensor([v]) for v in (3.0, 4.0, 6.0, 7.0)] + [None]
        utils = types.SimpleNamespace(
            is_model_parallel_parameter=lambda p: getattr(p, "mp", False)
        )
        with mock.patch.dict(
            sys.modules, {"deepspeed.runtime.utils": utils}
        ), mock.patch("torch.distributed.all_reduce") as reduce:
            self.assertEqual(norm(opt, grads, params).item(), 5.0)
            opt.model_parallel_rank = 1
            self.assertEqual(norm(opt, grads, params).item(), 4.0)
            self.assertEqual(norm(opt, [], []).item(), 0.0)
            self.assertEqual(reduce.call_count, 3)
            self.assertEqual(opt._model_parallel_all_reduce.call_count, 3)
            self.assertEqual(norm(opt, grads, params, norm_type=1), "native")
            opt.cpu_offload = True
            self.assertEqual(norm(opt, grads, params), "native")
