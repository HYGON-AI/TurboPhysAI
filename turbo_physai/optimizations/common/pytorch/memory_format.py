# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Channels-last memory format helpers for HIP and TorchInductor.

Logical tensor shapes remain channel-first (NCHW/NCDHW). Only physical stride
layouts are adjusted so model interfaces and checkpoints stay compatible.
"""

from __future__ import annotations

from typing import Any


def training_channels_last_enabled() -> bool:
    """Whether the HIP training NHWC/NDHWC path is enabled."""
    import torch

    return bool(getattr(torch.version, "hip", None))


def to_channels_last(tensor: Any, *, force: bool = False) -> Any:
    """Return *tensor* in channels-last format when enabled or forced.

    Four-dimensional tensors use ``channels_last`` (NHWC physical layout),
    five-dimensional tensors use ``channels_last_3d`` (NDHWC physical layout).
    Tensors of other ranks are returned unchanged.
    """
    import torch

    if not force and not training_channels_last_enabled():
        return tensor
    if tensor.dim() == 4:
        return tensor.contiguous(memory_format=torch.channels_last)
    if tensor.dim() == 5:
        return tensor.contiguous(memory_format=torch.channels_last_3d)
    return tensor


def apply_channels_last_conv_weights(
    module: Any, *, force: bool = False
) -> tuple[int, int]:
    """Convert every Conv2d/Conv3d weight below *module* to channels-last.

    Returns ``(conv2d_count, conv3d_count)`` converted by this call.
    """
    import torch
    from torch import nn

    if not force and not training_channels_last_enabled():
        return 0, 0

    conv2d_count = 0
    conv3d_count = 0
    for child in module.modules():
        if isinstance(child, nn.Conv2d):
            child.to(memory_format=torch.channels_last)
            conv2d_count += 1
        elif isinstance(child, nn.Conv3d):
            child.to(memory_format=torch.channels_last_3d)
            conv3d_count += 1
    return conv2d_count, conv3d_count


def validate_compile_channels_last() -> None:
    """Verify TorchInductor exposes ``force_stride_order`` for compiled 5D layout."""
    try:
        from torch._inductor.inductor_prims import force_stride_order
    except ImportError as exc:
        raise RuntimeError(
            "Channels-last compile layout repair requires Inductor force_stride_order"
        ) from exc
    if not callable(force_stride_order):
        raise RuntimeError("Inductor force_stride_order is unavailable")


def to_channels_last_3d_compiled(x: Any) -> Any:
    """Keep 5D tensors in NDHWC layout across both eager and Inductor-compiled graphs."""
    import torch

    if x.ndim != 5:
        return x
    if not torch.compiler.is_compiling():
        return x.contiguous(memory_format=torch.channels_last_3d)
    from torch._inductor.inductor_prims import force_stride_order

    _, c, t, h, w = x.shape
    return force_stride_order(x, [c * t * h * w, 1, h * w * c, w * c, c])
