# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Compile the same four hot paths as optimized FastWAM, on first use."""

import functools
import inspect
from contextvars import ContextVar
import os
import threading


_compile_enabled = ContextVar("fastwam_compile_enabled", default=True)


def inference_compile(original):
    """Apply the per-call inference flag without changing training compilation."""
    signature = inspect.signature(original)

    @functools.wraps(original)
    def wrapped(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        enabled = bound.arguments.get("compile_action_infer", False)
        token = _compile_enabled.set(bool(enabled))
        try:
            return original(*args, **kwargs)
        finally:
            _compile_enabled.reset(token)

    return wrapped


def compile_hotpath(original):
    compiled = None
    lock = threading.Lock()

    @functools.wraps(original)
    def wrapped(*args, **kwargs):
        nonlocal compiled
        if not _compile_enabled.get() or os.getenv("TURBO_PHYSAI_DISABLE_TORCH_COMPILE", "0") == "1":
            return original(*args, **kwargs)
        if compiled is None:
            with lock:
                if compiled is None:
                    import torch

                    compiled = torch.compile(
                        original,
                        mode=os.getenv(
                            "TURBO_PHYSAI_FASTWAM_COMPILE_MODE",
                            "max-autotune-no-cudagraphs",
                        ),
                    )
        return compiled(*args, **kwargs)

    return wrapped
