# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Real-valued rotary embedding for interleaved pairs."""


def rotate_pairs(x, cos, sin):
    """Rotate the last dimension. Callers own head layout, precision and casts."""
    import torch

    real, imag = x.unflatten(-1, (-1, 2)).unbind(-1)
    return torch.stack(
        (real * cos - imag * sin, real * sin + imag * cos), dim=-1
    ).flatten(-2)
