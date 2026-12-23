# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Opt-in PyTorch training optimizations."""

from ....engine.definitions import group, wrap


GC_FREEZE = group(
    "pytorch.gc_freeze",
    wrap(
        target="torch.optim.Optimizer.__init__",
        replacement=(
            "turbo_physai.optimizations.common.pytorch.gc_freeze."
            "optimizer_init_wrapper"
        ),
    ),
)
