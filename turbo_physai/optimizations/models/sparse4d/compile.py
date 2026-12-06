# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

import functools
import os

from ....engine.contracts import to_primitive


def compile_call_wrapper(original, options):
    """Compile a module call method without modifying its owning class."""
    import torch

    if os.getenv("TURBO_PHYSAI_DISABLE_TORCH_COMPILE", "0") == "1":
        return original

    mode = options.get("mode", "max-autotune-no-cudagraphs")
    return torch.compile(original, mode=mode)


def compile_wrapper(original, options):
    compiled = compile_call_wrapper(original, options)
    if compiled is original:
        return original

    @functools.wraps(original)
    def wrapped(*args, **kwargs):
        return compiled(*args, **kwargs)

    return wrapped


def compile_target_wrapper(original, options):
    """Compile a target method with shared and method-specific options."""
    import torch

    if os.getenv("TURBO_PHYSAI_DISABLE_TORCH_COMPILE", "0") == "1":
        return original

    compile_kwargs = to_primitive(options)
    method_options = compile_kwargs.pop("methods", {})
    compile_kwargs.update(method_options.get(original.__name__, {}))
    return torch.compile(original, **compile_kwargs)
