# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Reusable DeepSpeed HCU optimization declarations."""

from __future__ import annotations

from ....engine.definitions import group, wrap

ZERO_STAGE_1_AND_2 = "deepspeed.runtime.zero.stage_1_and_2"

ZERO_FAST_FLATTEN_DENSE_TENSORS = group(
    "deepspeed.zero.fast_flatten_dense_tensors",
    wrap(
        target=f"{ZERO_STAGE_1_AND_2}._flatten_dense_tensors",
        replacement="turbo_physai.optimizations.common.deepspeed.zero.fast_flatten_dense_tensors_wrapper",
        collect_target_hash=False,
    ),
)

ZERO_FAST_GRAD_NORM = group(
    "deepspeed.zero.fast_grad_norm",
    wrap(
        target=f"{ZERO_STAGE_1_AND_2}.DeepSpeedZeroOptimizer.get_grad_norm_direct",
        replacement="turbo_physai.optimizations.common.deepspeed.zero.fast_get_grad_norm_direct_wrapper",
        collect_target_hash=False,
    ),
)

ZERO_FAST_OVERFLOW = group(
    "deepspeed.zero.fast_overflow",
    wrap(
        target=f"{ZERO_STAGE_1_AND_2}.DeepSpeedZeroOptimizer.has_overflow_partitioned_grads_serial",
        replacement="turbo_physai.optimizations.common.deepspeed.zero.fast_has_overflow_partitioned_grads_wrapper",
        collect_target_hash=False,
    ),
)

__all__ = [
    "ZERO_FAST_FLATTEN_DENSE_TENSORS",
    "ZERO_FAST_GRAD_NORM",
    "ZERO_FAST_OVERFLOW",
]
