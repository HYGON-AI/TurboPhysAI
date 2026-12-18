# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Real-valued rotary embedding helpers for interleaved channel pairs."""

from __future__ import annotations

from typing import Any


def rotate_pairs(x: Any, cos: Any, sin: Any) -> Any:
    """Rotate the last dimension as interleaved (real, imag) pairs.

    Callers own head layout, working precision and output casts.
    """
    import torch

    real, imag = x.unflatten(-1, (-1, 2)).unbind(-1)
    return torch.stack(
        (real * cos - imag * sin, real * sin + imag * cos), dim=-1
    ).flatten(-2)


def rotate_complex_real(x: Any, freqs: Any, *, work_dtype: Any = None) -> Any:
    """Apply complex rotary frequencies using real arithmetic via ``rotate_pairs``."""
    import torch

    dtype = torch.float64 if work_dtype is None else work_dtype
    cos = freqs.real.to(device=x.device, dtype=dtype)
    sin = freqs.imag.to(device=x.device, dtype=dtype)
    return rotate_pairs(x.to(dtype), cos, sin).to(x.dtype)
