# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Eliminate per-step debug barriers, backward cache flushes, and step GC stalls."""

from __future__ import annotations

from collections.abc import Mapping
import functools
import gc
import threading
from typing import Any

_STEP_STATE = threading.local()


class _SkipDebugBarrierCounter:
    """Counter whose ``% 1`` evaluates non-zero so debug barrier blocks are skipped."""

    def __init__(self, value: int = 0) -> None:
        self.value = value

    def __mod__(self, other: int) -> int:
        if other == 1:
            return 1
        return self.value % other

    def __iadd__(self, other: int) -> "_SkipDebugBarrierCounter":
        self.value += other
        return self

    def __add__(self, other: int) -> "_SkipDebugBarrierCounter":
        return _SkipDebugBarrierCounter(self.value + other)

    def __int__(self) -> int:
        return self.value


def noop_cacher_hook(module, grad_input, grad_output):
    """No-op replacement for per-block backward ``torch.cuda.empty_cache()`` hook."""
    del module, grad_input, grad_output
    return None


def training_loss_skip_barrier_wrapper(original: Any, options: Mapping[str, Any]):
    del options

    @functools.wraps(original)
    def wrapped(self, *args: Any, **kwargs: Any):
        if not isinstance(getattr(self, "call_count", None), _SkipDebugBarrierCounter):
            existing = getattr(self, "call_count", 0)
            self.call_count = _SkipDebugBarrierCounter(
                int(existing) if isinstance(existing, int) else 0
            )
        return original(self, *args, **kwargs)

    return wrapped


def _set_post_forward_cleanup_window(active: bool) -> None:
    _STEP_STATE.skip_step_cleanup = active


def _in_post_forward_cleanup_window() -> bool:
    return bool(getattr(_STEP_STATE, "skip_step_cleanup", False))


def wan_training_forward_wrapper(original: Any, options: Mapping[str, Any]):
    del options
    frozen = False

    @functools.wraps(original)
    def wrapped(self, *args: Any, **kwargs: Any):
        nonlocal frozen
        if not frozen:
            gc.freeze()
            frozen = True
        _set_post_forward_cleanup_window(False)
        result = original(self, *args, **kwargs)
        # tools/train.py immediately invokes gc.collect() and torch.cuda.empty_cache()
        # between model(data) and accelerator.backward(loss).
        _set_post_forward_cleanup_window(True)
        return result

    return wrapped


def accelerator_backward_wrapper(original: Any, options: Mapping[str, Any]):
    del options

    @functools.wraps(original)
    def wrapped(self, *args: Any, **kwargs: Any):
        _set_post_forward_cleanup_window(False)
        return original(self, *args, **kwargs)

    return wrapped


def cuda_empty_cache_wrapper(original: Any, options: Mapping[str, Any]):
    del options

    @functools.wraps(original)
    def wrapped(*args: Any, **kwargs: Any):
        if _in_post_forward_cleanup_window():
            return None
        return original(*args, **kwargs)

    return wrapped


def optimizer_step_wrapper(original, options):
    """Advance the upstream ModelLogger on optimizer boundaries only."""

    @functools.wraps(original)
    def wrapped(self, accelerator, *args, **kwargs):
        if accelerator.sync_gradients:
            return original(self, accelerator, *args, **kwargs)
        return None

    return wrapped


def ema_save_wrapper(original, options):
    """Skip repeated EMA writes between two optimizer steps."""
    from accelerate.state import GradientState

    @functools.wraps(original)
    def wrapped(self, target, *args, **kwargs):
        if GradientState().sync_gradients:
            return original(self, target, *args, **kwargs)
        return target

    return wrapped
