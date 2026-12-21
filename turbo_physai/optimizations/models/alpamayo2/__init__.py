# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Alpamayo 2 training stage, fixed for the lifetime of a training process."""

import os

STAGE = os.environ.get("ALPAMAYO2_STAGE", "1")
if STAGE not in ("1", "2"):
    raise ValueError("ALPAMAYO2_STAGE must be 1 (vlm) or 2 (expert)")
IS_STAGE1 = STAGE == "1"
TRAINING_STAGE = "vlm" if IS_STAGE1 else "expert"
PASS_NAME = f"alpamayo2_stage{STAGE}_z3"


def stage1_only(*args, **kwargs):
    return IS_STAGE1


def stage1_condition(condition):
    """Bind a Stage 1 runtime predicate once and skip it entirely for experts."""
    return condition if IS_STAGE1 else stage1_only
