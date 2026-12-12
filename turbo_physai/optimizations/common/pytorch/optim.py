# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Shared optimizer defaults and dense gradient packing."""

from __future__ import annotations

from collections.abc import Mapping
import functools
from typing import Any


def adamw_fused_wrapper(original: Any, options: Mapping[str, Any]):
    """Preserve explicit optimizer choices and leave parameter iterators untouched."""
    cuda_only = options.get("cuda_only", False)

    @functools.wraps(original)
    def adamw_factory(*args: Any, **kwargs: Any):
        import torch

        if (
            "fused" not in kwargs
            and not kwargs.get("foreach")
            and not kwargs.get("differentiable")
            and (not cuda_only or torch.cuda.is_available())
        ):
            kwargs["fused"] = True
        return original(*args, **kwargs)

    return adamw_factory


def fast_flatten_dense_tensors_wrapper(original: Any, options: Mapping[str, Any]):
    del options

    @functools.wraps(original)
    def wrapped(tensors):
        import torch

        tensors = list(tensors)
        n_tensors = len(tensors)
        if n_tensors == 0:
            return original(tensors)
        if n_tensors == 1:
            return tensors[0].contiguous().view(-1)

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

    return wrapped
