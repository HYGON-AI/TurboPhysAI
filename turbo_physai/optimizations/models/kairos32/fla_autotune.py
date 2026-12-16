# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Sanitize bundled ``fla_local`` Triton autotune configs for HCU hardware.

HCU BW uses Wavefront-64 (maximum 16 warps per block instead of 32) and 64 KiB
LDS shared memory (requiring ``num_stages=1`` on ``chunk_delta_h`` kernels).
Each wrapper filters the target kernel's ``Autotuner.configs`` list lazily on
first call without affecting non-AMD/HCU devices.
"""

from __future__ import annotations

from collections.abc import Mapping
import copy
import functools
import importlib
from typing import Any


def _is_amd_backend(fla_utils: Any) -> bool:
    return bool(getattr(fla_utils, "is_amd", False))


def _has_ampere_shared_mem(fla_utils: Any) -> bool:
    checker = getattr(fla_utils, "check_shared_mem", None)
    if callable(checker):
        return bool(checker("ampere"))
    return True


def _sanitize_max_warps(kernel: Any, max_warps: int = 16, replace_32: bool = False) -> None:
    if not hasattr(kernel, "configs"):
        kernel = getattr(kernel, "fn", kernel)  # @triton.heuristics wraps @triton.autotune
    configs = getattr(kernel, "configs", None)
    if not configs:
        return
    filtered = []
    seen = set()
    for cfg in configs:
        warps = getattr(cfg, "num_warps", None)
        if warps is not None and warps > max_warps:
            if not replace_32:
                continue
            cfg = copy.copy(cfg)
            cfg.num_warps = max_warps
        key = (
            tuple(sorted(getattr(cfg, "kwargs", {}).items())),
            getattr(cfg, "num_warps", None),
            getattr(cfg, "num_stages", None),
            getattr(cfg, "num_ctas", None),
        )
        if key not in seen:
            seen.add(key)
            filtered.append(cfg)
    if filtered:
        kernel.configs = filtered


def _sanitize_num_stages_one(kernel: Any) -> None:
    if not hasattr(kernel, "configs"):
        kernel = getattr(kernel, "fn", kernel)  # @triton.heuristics wraps @triton.autotune
    configs = getattr(kernel, "configs", None)
    if not configs:
        return
    updated = []
    seen = set()
    for cfg in configs:
        clone = copy.copy(cfg)
        clone.num_stages = 1
        key = (
            tuple(sorted(getattr(clone, "kwargs", {}).items())),
            getattr(clone, "num_warps", None),
            clone.num_stages,
            getattr(clone, "num_ctas", None),
        )
        if key not in seen:
            seen.add(key)
            updated.append(clone)
    if updated:
        kernel.configs = updated


def _make_warps_wrapper(
    module_name: str,
    kernel_name: str,
    *,
    replace_32: bool = False,
):
    def factory(original: Any, options: Mapping[str, Any]):
        del options
        sanitized = False

        @functools.wraps(original)
        def wrapped(*args: Any, **kwargs: Any):
            nonlocal sanitized
            if not sanitized:
                fla_utils = importlib.import_module(
                    "kairos.pipelines.diffsynth._impl.fla_local.utils"
                )
                if _is_amd_backend(fla_utils):
                    mod = importlib.import_module(module_name)
                    kernel = getattr(mod, kernel_name, None)
                    if kernel is not None:
                        _sanitize_max_warps(kernel, max_warps=16, replace_32=replace_32)
                sanitized = True
            return original(*args, **kwargs)

        return wrapped

    return factory


causal_conv1d_bwd_wrapper = _make_warps_wrapper(
    "kairos.pipelines.diffsynth._impl.fla_local.modules.convolution",
    "causal_conv1d_bwd_kernel",
)
grpo_loss_wrapper = _make_warps_wrapper(
    "kairos.pipelines.diffsynth._impl.fla_local.modules.grpo",
    "grpo_bwd_kernel",
    replace_32=True,
)
prepare_position_ids_wrapper = _make_warps_wrapper(
    "kairos.pipelines.diffsynth._impl.fla_local.ops.utils.index",
    "prepare_position_ids_kernel",
)
logsumexp_fwd_wrapper = _make_warps_wrapper(
    "kairos.pipelines.diffsynth._impl.fla_local.ops.utils.logsumexp",
    "logsumexp_fwd_kernel",
)
pack_sequence_wrapper = _make_warps_wrapper(
    "kairos.pipelines.diffsynth._impl.fla_local.ops.utils.pack",
    "packunpack_sequence_kernel",
)


def chunk_delta_h_fwd_wrapper(original: Any, options: Mapping[str, Any]):
    del options
    sanitized = False

    @functools.wraps(original)
    def wrapped(*args: Any, **kwargs: Any):
        nonlocal sanitized
        if not sanitized:
            fla_utils = importlib.import_module(
                "kairos.pipelines.diffsynth._impl.fla_local.utils"
            )
            if not _has_ampere_shared_mem(fla_utils):
                mod = importlib.import_module(
                    "kairos.pipelines.diffsynth._impl.fla_local.ops.common.chunk_delta_h"
                )
                kernel = getattr(
                    mod, "chunk_gated_delta_rule_fwd_kernel_h_blockdim64", None
                )
                if kernel is not None:
                    _sanitize_num_stages_one(kernel)
            sanitized = True
        return original(*args, **kwargs)

    return wrapped
