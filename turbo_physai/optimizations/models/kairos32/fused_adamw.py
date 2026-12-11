# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Enable fused AdamW by default on GPU/HCU devices."""

from __future__ import annotations

from collections.abc import Mapping
import functools
from typing import Any


def adamw_fused_wrapper(original: Any, options: Mapping[str, Any]):
    del options

    @functools.wraps(original)
    def adamw_factory(*args: Any, **kwargs: Any):
        import torch

        if torch.cuda.is_available() and "fused" not in kwargs:
            kwargs["fused"] = True
        return original(*args, **kwargs)

    return adamw_factory
