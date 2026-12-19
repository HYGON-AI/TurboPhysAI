# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for channels-last 3D causal convolution fast-padding helpers."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from turbo_physai.optimizations.common.pytorch import causal_conv3d as cc3d  # noqa: E402


@pytest.mark.parametrize("pad_t", [0, 1, 2])
@pytest.mark.parametrize("stride", [(1, 1, 1), (1, 2, 2)])
def test_causal_conv3d_fast_pad_matches_reference_forward_and_backward(
    monkeypatch, pad_t, stride
):
    torch.manual_seed(0)
    conv = nn.Conv3d(4, 6, kernel_size=(3, 3, 3), stride=stride)
    conv.weight.data = conv.weight.data.to(memory_format=torch.channels_last_3d)
    padding = (1, 1, 1, 1, pad_t, 0)

    x_ref = torch.randn(1, 4, 3, 8, 8).to(memory_format=torch.channels_last_3d)
    x_ref.requires_grad_(True)
    x_fast = x_ref.detach().clone().to(memory_format=torch.channels_last_3d)
    x_fast.requires_grad_(True)

    ref = F.conv3d(F.pad(x_ref, padding), conv.weight, conv.bias, stride, 0)

    monkeypatch.setattr(torch.version, "hip", "6.0")
    fast = cc3d.causal_conv3d_channels_last_3d(
        x_fast, conv.weight, conv.bias, stride=stride, padding=padding
    )

    assert fast.is_contiguous(memory_format=torch.channels_last_3d)
    torch.testing.assert_close(fast, ref, atol=1e-6, rtol=1e-6)

    grad_out = torch.randn_like(ref)
    ref_grad = torch.autograd.grad(ref, x_ref, grad_out)[0]
    fast_grad = torch.autograd.grad(fast, x_fast, grad_out)[0]
    torch.testing.assert_close(fast_grad, ref_grad, atol=1e-6, rtol=1e-6)


def test_causal_conv3d_fallback_conditions(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None)
    assert not cc3d.supports_channels_last_3d_fast_pad((1, 1, 1, 1, 2, 0))
    assert cc3d.supports_channels_last_3d_fast_pad((1, 1, 1, 1, 2, 0), force=True)

    # Asymmetric spatial padding, right temporal padding, or non-zero mode fall back.
    assert not cc3d.supports_channels_last_3d_fast_pad((1, 2, 1, 1, 2, 0), force=True)
    assert not cc3d.supports_channels_last_3d_fast_pad((1, 1, 1, 1, 2, 1), force=True)
    assert not cc3d.supports_channels_last_3d_fast_pad(
        (1, 1, 1, 1, 2, 0), padding_mode="replicate", force=True
    )

    # Non-HIP fallback still matches F.pad + F.conv3d.
    torch.manual_seed(1)
    conv = nn.Conv3d(2, 3, kernel_size=(3, 3, 3))
    x = torch.randn(1, 2, 3, 6, 6)
    padding = (1, 1, 1, 1, 2, 0)
    out = cc3d.causal_conv3d_channels_last_3d(
        x, conv.weight, conv.bias, padding=padding
    )
    ref = F.conv3d(F.pad(x, padding), conv.weight, conv.bias, 1, 0)
    torch.testing.assert_close(out, ref, atol=1e-6, rtol=1e-6)


def test_pad_temporal_uses_f_pad_when_compiling(monkeypatch):
    calls = []
    real_pad = F.pad

    def spy_pad(tensor, pad, *args, **kwargs):
        calls.append(tuple(pad))
        return real_pad(tensor, pad, *args, **kwargs)

    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    monkeypatch.setattr(F, "pad", spy_pad)

    x = torch.randn(1, 2, 3, 4, 4).to(memory_format=torch.channels_last_3d)
    out = cc3d.pad_temporal_channels_last_3d(x, 2)
    assert calls == [(0, 0, 0, 0, 2, 0)]
    assert out.shape == (1, 2, 5, 4, 4)
