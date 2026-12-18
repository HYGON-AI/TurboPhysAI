# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for real-valued rotary embedding helpers."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from turbo_physai.optimizations.common.pytorch.rotary import (  # noqa: E402
    rotate_complex_real,
    rotate_pairs,
)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16])
def test_rotate_complex_real_matches_complex_reference_forward_and_backward(dtype):
    torch.manual_seed(42)
    x = torch.randn(2, 5, 4, 16, dtype=dtype, requires_grad=True)
    angles = torch.randn(1, 5, 1, 8, dtype=torch.float64)
    freqs = torch.polar(torch.ones_like(angles), angles)

    ref_c = torch.view_as_complex(x.to(torch.float64).unflatten(-1, (-1, 2)))
    expected = torch.view_as_real(ref_c * freqs).flatten(-2).to(dtype)
    grad = torch.randn_like(x)
    expected_grad = torch.autograd.grad(expected, x, grad)[0]

    actual = rotate_complex_real(x, freqs)
    actual_grad = torch.autograd.grad(actual, x, grad)[0]

    assert torch.equal(actual, expected)
    tol = 0.016 if dtype == torch.bfloat16 else 1e-6
    torch.testing.assert_close(actual_grad, expected_grad, atol=tol, rtol=1e-5)


def test_rotate_pairs_fp32_work_dtype_forward_and_backward():
    torch.manual_seed(7)
    x = torch.randn(2, 5, 3, 8, dtype=torch.float32, requires_grad=True)
    angles = torch.randn(5, 1, 4, dtype=torch.float32)
    cos = torch.cos(angles)
    sin = torch.sin(angles)

    actual = rotate_pairs(x, cos, sin)
    freqs = torch.complex(cos, sin)
    expected = torch.view_as_real(
        torch.view_as_complex(x.unflatten(-1, (-1, 2))) * freqs
    ).flatten(-2)

    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
    grad = torch.randn_like(x)
    torch.testing.assert_close(
        torch.autograd.grad(actual, x, grad)[0],
        torch.autograd.grad(expected, x, grad)[0],
        atol=1e-6,
        rtol=1e-6,
    )
