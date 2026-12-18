# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for shared PyTorch channels-last memory format helpers."""

from __future__ import annotations

import sys
import types

import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

from turbo_physai.optimizations.common.pytorch import memory_format as mf  # noqa: E402


def test_to_channels_last_is_disabled_on_non_hip(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None)
    tensor = torch.randn(2, 3, 4, 5)
    assert mf.training_channels_last_enabled() is False
    assert mf.to_channels_last(tensor) is tensor


def test_to_channels_last_handles_4d_5d_and_leaves_other_ranks(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", "6.0")
    t4 = torch.randn(2, 3, 4, 5)
    t5 = torch.randn(2, 3, 2, 4, 5)
    t3 = torch.randn(2, 4, 8)

    assert mf.to_channels_last(t4).is_contiguous(memory_format=torch.channels_last)
    assert mf.to_channels_last(t5).is_contiguous(memory_format=torch.channels_last_3d)
    assert mf.to_channels_last(t3) is t3


def test_apply_channels_last_conv_weights_only_changes_convolutions(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None)
    module = nn.Sequential(
        nn.Conv2d(3, 4, kernel_size=3),
        nn.Conv3d(4, 4, kernel_size=3),
        nn.Linear(4, 5),
    )
    assert mf.apply_channels_last_conv_weights(module) == (0, 0)

    counts = mf.apply_channels_last_conv_weights(module, force=True)
    assert counts == (1, 1)
    assert module[0].weight.is_contiguous(memory_format=torch.channels_last)
    assert module[1].weight.is_contiguous(memory_format=torch.channels_last_3d)


def test_to_channels_last_3d_compiled_eager_and_compiling(monkeypatch):
    t4 = torch.randn(2, 3, 4, 4)
    assert mf.to_channels_last_3d_compiled(t4) is t4

    t5 = torch.randn(1, 3, 2, 4, 5)
    eager = mf.to_channels_last_3d_compiled(t5)
    assert eager.is_contiguous(memory_format=torch.channels_last_3d)

    recorded = []
    fake_prims = types.ModuleType("torch._inductor.inductor_prims")

    def fake_force_stride_order(tensor, order):
        recorded.append((tensor, list(order)))
        return tensor

    fake_prims.force_stride_order = fake_force_stride_order
    fake_inductor = types.ModuleType("torch._inductor")
    fake_inductor.inductor_prims = fake_prims
    monkeypatch.setitem(sys.modules, "torch._inductor", fake_inductor)
    monkeypatch.setitem(sys.modules, "torch._inductor.inductor_prims", fake_prims)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)

    mf.validate_compile_channels_last()
    out = mf.to_channels_last_3d_compiled(t5)
    assert out is t5
    assert recorded == [(t5, [3 * 2 * 4 * 5, 1, 4 * 5 * 3, 5 * 3, 3])]
