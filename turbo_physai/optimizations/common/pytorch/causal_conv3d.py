# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Channels-last 3D causal convolution fast-padding helpers for HIP/HCU.

In PyTorch HIP, ``F.pad(x, (pw, pw, ph, ph, pt, 0))`` downgrades a
``channels_last_3d`` (NDHWC) tensor to ``contiguous_format`` (NCDHW), forcing
an extra full-tensor layout conversion before ``F.conv3d``.  Pre-allocating
only the asymmetric left temporal padding in ``channels_last_3d`` and passing
symmetric spatial ``(0, ph, pw)`` directly to ``F.conv3d`` preserves NDHWC
layout end-to-end with bit-exact semantics.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def supports_channels_last_3d_fast_pad(
    padding: Sequence[int],
    *,
    padding_mode: str = "zeros",
    force: bool = False,
) -> bool:
    """Return whether 6-element ``F.pad`` padding can use the NDHWC fast path."""
    import torch

    if not force and not getattr(torch.version, "hip", None):
        return False
    return (
        padding_mode == "zeros"
        and len(padding) == 6
        and padding[0] == padding[1]
        and padding[2] == padding[3]
        and padding[0] >= 0
        and padding[2] >= 0
        and padding[4] >= 0
        and padding[5] == 0
    )


def pad_temporal_channels_last_3d(x: Any, pad_t: int) -> Any:
    """Apply left-only temporal zero padding while keeping ``channels_last_3d``."""
    import torch
    import torch.nn.functional as F

    if pad_t > 0:
        if torch.compiler.is_compiling():
            return F.pad(x, (0, 0, 0, 0, pad_t, 0))
        b, c, t, h, w = x.shape
        padded = torch.empty(
            (b, c, t + pad_t, h, w),
            dtype=x.dtype,
            device=x.device,
            memory_format=torch.channels_last_3d,
        )
        padded[:, :, :pad_t].zero_()
        padded[:, :, pad_t:].copy_(x)
        return padded

    if not torch.compiler.is_compiling() and not x.is_contiguous(
        memory_format=torch.channels_last_3d
    ):
        return x.contiguous(memory_format=torch.channels_last_3d)
    return x


def causal_conv3d_channels_last_3d(
    x: Any,
    weight: Any,
    bias: Any = None,
    *,
    stride: Any = 1,
    padding: Sequence[int] = (0, 0, 0, 0, 0, 0),
    dilation: Any = 1,
    groups: int = 1,
    padding_mode: str = "zeros",
    force: bool = False,
) -> Any:
    """Run causal 3D convolution without ``F.pad`` NDHWC->NCDHW layout thrash.

    Expects 6-element ``F.pad`` ordering ``(pad_w_l, pad_w_r, pad_h_l, pad_h_r,
    pad_t_l, pad_t_r)``.  When the fast-pad preconditions are not met (e.g.,
    non-HIP host without ``force=True``, asymmetric spatial padding, non-zero
    right temporal padding, or non-zero padding mode), falls back to standard
    ``F.pad`` followed by ``F.conv3d``.
    """
    import torch
    import torch.nn.functional as F

    if supports_channels_last_3d_fast_pad(
        padding, padding_mode=padding_mode, force=force
    ):
        x = pad_temporal_channels_last_3d(x, int(padding[4]))
        out = F.conv3d(
            x,
            weight,
            bias,
            stride,
            (0, int(padding[2]), int(padding[0])),
            dilation,
            groups,
        )
        if not torch.compiler.is_compiling() and not out.is_contiguous(
            memory_format=torch.channels_last_3d
        ):
            out = out.contiguous(memory_format=torch.channels_last_3d)
        return out

    mode = "constant" if padding_mode == "zeros" else padding_mode
    x = F.pad(x, tuple(padding), mode=mode)
    return F.conv3d(x, weight, bias, stride, 0, dilation, groups)
