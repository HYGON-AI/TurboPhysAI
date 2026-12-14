# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Pure-Python declarations for reusable MoGe optimizations."""

from __future__ import annotations

from ....engine.definitions import group, replace


MOGE_FOCAL_GPU = group(
    "moge.focal-gpu",
    replace(
        target="moge.model.v2.recover_focal_shift",
        replacement=(
            "turbo_physai.optimizations.common.moge.moge_focal_gpu."
            "recover_focal_shift"
        ),
    ),
)


__all__ = ["MOGE_FOCAL_GPU"]
