# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Reusable PyTorch HCU optimization declarations."""

from __future__ import annotations

from ....engine.definitions import group, wrap

FUSED_ADAMW = group(
    "pytorch.fused_adamw",
    wrap(
        target="torch.optim.AdamW",
        replacement="turbo_physai.optimizations.common.pytorch.optim.adamw_fused_wrapper",
        collect_target_hash=False,
    ),
)

__all__ = ["FUSED_ADAMW"]
