# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Shared PyTorch dense tensor flattening optimization for HCU/ROCm."""

from __future__ import annotations

from collections.abc import Mapping
import functools
from typing import Any


def fast_flatten_dense_tensors_wrapper(original: Any, options: Mapping[str, Any]):
    """Pack same-device, same-dtype dense GPU/HCU tensors via pre-allocated copies.

    Avoids ROCm ``CatArrayBatchedCopy_contig`` stalls on large parameter lists
    while falling back to ``original`` for autograd-tracked inputs, CPU tensors,
    or heterogeneous devices/dtypes.
    """
    del options
    if getattr(original, "_turbo_physai_fast_flatten", False):
        return original

    @functools.wraps(original)
    def wrapped(tensors):
        import torch

        tensors = list(tensors)
        n_tensors = len(tensors)
        if n_tensors == 0:
            return original(tensors)
        if n_tensors == 1:
            return tensors[0].contiguous().view(-1)

        if torch.is_grad_enabled() and any(t.requires_grad for t in tensors):
            return original(tensors)

        first = tensors[0]
        dev = first.device
        dtype = first.dtype
        if dev.type == "cuda" and all(
            t.device == dev and t.dtype == dtype for t in tensors
        ):
            total = sum(t.numel() for t in tensors)
            flat = torch.empty(total, dtype=dtype, device=dev)
            offset = 0
            for tensor in tensors:
                numel = tensor.numel()
                if numel:
                    flat.narrow(0, offset, numel).copy_(tensor.contiguous().view(-1))
                    offset += numel
            return flat
        return original(tensors)

    wrapped._turbo_physai_fast_flatten = True
    return wrapped
