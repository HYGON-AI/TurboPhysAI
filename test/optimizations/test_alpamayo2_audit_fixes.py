# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Regression checks for Engine dispatch and communication-group lifetime."""

from types import SimpleNamespace

import pytest
import torch

from turbo_physai.engine.execution.replacements.base import prepare_runtime_condition
from turbo_physai.optimizations.models.alpamayo2 import catalog, channels_last, grad_norm_compile, zero3_overlap


def dispatch(member, original, implementation):
    assert member.runtime_condition is not None
    return prepare_runtime_condition(member, original, implementation)[0]


def test_conditions_pass_engine_signature_check_for_live_targets():
    from deepspeed.runtime.zero.stage3 import DeepSpeedZeroOptimizer_Stage3
    from turbo_physai.engine.checking.checker import _signature_compatible
    assert _signature_compatible(torch.nn.Conv3d.forward, channels_last.is_patch_projection)
    assert _signature_compatible(DeepSpeedZeroOptimizer_Stage3.get_grad_norm_direct,
                                 grad_norm_compile.supports_grad_norm)


def test_norm_condition_accepts_original_method_keywords():
    assert grad_norm_compile.supports_grad_norm(self=SimpleNamespace(model_parallel_rank=0),
                                               gradients=[torch.ones(2)], params=[], norm_type=2)


@pytest.mark.parametrize("norm_type, rank, nonempty", [(1, 0, True), (2, 1, True), (2, 0, False)])
def test_engine_routes_unsupported_norm_calls_to_original(norm_type, rank, nonempty):
    member, = catalog.GRAD_NORM_COMPILE.replacements
    calls = []
    original = lambda *a, **k: calls.append("original")
    optimized = lambda *a, **k: pytest.fail("inapplicable norm reached optimized path")
    wrapped = dispatch(member, original, optimized)
    wrapped(SimpleNamespace(model_parallel_rank=rank), [torch.ones(2)] if nonempty else [], [], norm_type=norm_type)
    assert calls == ["original"]


def test_engine_routes_l2_norm_to_optimized_path():
    member, = catalog.GRAD_NORM_COMPILE.replacements
    wrapped = dispatch(member, lambda *a, **k: pytest.fail("original norm called"), lambda *a, **k: "compiled")
    assert wrapped(SimpleNamespace(model_parallel_rank=0), [torch.ones(2)], []) == "compiled"


def test_engine_keeps_unmarked_convolutions_untouched():
    member = catalog.CHANNELS_LAST_VISION.replacements[1]
    original = lambda module, input: input
    wrapped = dispatch(member, original, channels_last.conv3d_forward_wrapper(original, {}))
    x = torch.randn(2, 3, 2, 4, 4, requires_grad=True)
    assert wrapped(SimpleNamespace(), input=x) is x
    y = wrapped(SimpleNamespace(_alpamayo_channels_last_3d=True), x)
    assert y.is_contiguous(memory_format=torch.channels_last_3d)
    y.sum().backward()
    torch.testing.assert_close(x.grad, torch.ones_like(x))


def test_overlap_accepts_four_ranks_with_eight_visible_devices(monkeypatch):
    dist = torch.distributed
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 4)
    monkeypatch.setattr(dist, "get_process_group_ranks", lambda group: list(range(4)))
    monkeypatch.setattr(dist, "get_backend", lambda group: "nccl")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 8)
    group = object()
    monkeypatch.setattr(dist, "new_group", lambda **kwargs: group)
    def original(owner):
        owner.dp_process_group = object()
        owner.reduce_scatter = True
        owner.sequence_parallel_size = 1
        owner.all2all_process_group = None
    owner = SimpleNamespace()
    zero3_overlap.optimizer_init_wrapper(original, {})(owner)
    assert owner._alpamayo_gradient_reduce_group is group


@pytest.mark.parametrize("original_fails, cleanup_fails", [(True, False), (False, True), (True, True)])
def test_overlap_cleans_group_even_when_original_destroy_fails(monkeypatch, original_fails, cleanup_fails):
    events = []
    group = object()
    owner = SimpleNamespace(_alpamayo_gradient_reduce_group=group)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    def original(owner):
        events.append("original")
        if original_fails:
            raise ValueError("original failed")
    def destroy(actual):
        assert actual is group
        events.append("cleanup")
        if cleanup_fails:
            raise RuntimeError("cleanup failed")
    monkeypatch.setattr(torch.distributed, "destroy_process_group", destroy)
    with pytest.raises(RuntimeError if cleanup_fails else ValueError) as caught:
        zero3_overlap.optimizer_destroy_wrapper(original, {})(owner)
    assert events == ["original", "cleanup"]
    if cleanup_fails:
        assert owner._alpamayo_gradient_reduce_group is group
        if original_fails:
            assert isinstance(caught.value.__context__, ValueError)
    else:
        assert owner._alpamayo_gradient_reduce_group is None


def test_no_optimization_group_declares_another_group_dependency():
    groups = [value for value in vars(catalog).values() if hasattr(value, "definition")]
    assert len(groups) == 10
    assert all(not group.definition.depends_on for group in groups)
