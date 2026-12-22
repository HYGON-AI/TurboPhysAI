# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Compile the same four hot paths as optimized FastWAM, on first use."""

import functools
import inspect
from contextvars import ContextVar
import os
import threading

_compile_enabled = ContextVar("fastwam_compile_enabled", default=True)
_kv_cache_path = ContextVar("fastwam_kv_cache_path", default=False)


def kv_cache_scope(original):
    """Mark calls inside KV-cache prefill/decode so by_path compile caches isolate them."""

    @functools.wraps(original)
    def wrapped(*args, **kwargs):
        token = _kv_cache_path.set(True)
        try:
            return original(*args, **kwargs)
        finally:
            _kv_cache_path.reset(token)

    return wrapped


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


def compile_hotpath(original, *, by_path=False):
    compiled = {}
    isolate = None
    lock = threading.Lock()

    @functools.wraps(original)
    def wrapped(*args, **kwargs):
        nonlocal isolate
        cached = by_path and (kwargs.pop("_kv_cache", False) or _kv_cache_path.get())
        if not _compile_enabled.get() or os.getenv("TURBO_PHYSAI_DISABLE_TORCH_COMPILE", "0") == "1":
            return original(*args, **kwargs)
        import torch

        key = "shared"
        if isolate is None:
            isolate = by_path and "isolate_recompiles" in inspect.signature(torch.compile).parameters
        if isolate:
            key = "cached" if cached else ("train" if args[0].training else "joint")
        if key not in compiled:
            with lock:
                if key not in compiled:
                    options = {"isolate_recompiles": True} if key != "shared" else {}
                    mode = os.getenv("TURBO_PHYSAI_FASTWAM_COMPILE_MODE")
                    if mode:
                        options["mode"] = mode
                    compiled[key] = torch.compile(original, **options)
        return compiled[key](*args, **kwargs)

    return wrapped
