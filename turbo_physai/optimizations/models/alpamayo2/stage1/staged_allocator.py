# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Limit allocator splitting while loading weights and initializing optimizer state."""

import os
from functools import wraps

import torch


def default_allocator(*args, **kwargs):
    return not any(os.getenv(key) for key in (
        "PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_HIP_ALLOC_CONF"
    ))


def _phase(original, setting):
    @wraps(original)
    def wrapped(*args, **kwargs):
        torch._C._accelerator_setAllocatorSettings(setting)
        try:
            return original(*args, **kwargs)
        except BaseException:
            torch._C._accelerator_setAllocatorSettings("")
            raise
    return wrapped


def init_wrapper(original, options):
    return _phase(original, "max_split_size_mb:32")


def begin_wrapper(original, options):
    @wraps(original)
    def wrapped(self, args, state, control):
        self._alpamayo_first_step = state.global_step + 1
        torch._C._accelerator_setAllocatorSettings("max_split_size_mb:128")
        return original(self, args, state, control)
    return wrapped


def first_step(self, args, state, control):
    return state.global_step == getattr(self, "_alpamayo_first_step", None)


def end_wrapper(original, options):
    return _phase(original, "")
