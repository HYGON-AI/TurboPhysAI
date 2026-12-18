# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Reusable PyTorch HCU optimization declarations."""

from __future__ import annotations

from ....engine.definitions import group, wrap

FAST_FLATTEN_DENSE_TENSORS = group(
    "pytorch.fast_flatten_dense_tensors",
    wrap(
        target="torch._utils._flatten_dense_tensors",
        replacement="turbo_physai.optimizations.common.pytorch.optim.fast_flatten_dense_tensors_wrapper",
        collect_target_hash=False,
    ),
)

__all__ = ["FAST_FLATTEN_DENSE_TENSORS"]
