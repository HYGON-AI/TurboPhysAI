# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Eliminate per-step debug barriers, backward cache flushes, and step GC stalls."""

from __future__ import annotations

from collections.abc import Mapping
import functools
import gc
import sys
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


def _accumulate_depth() -> int:
    return int(getattr(_STEP_STATE, "accumulate_depth", 0))


class _CleanupWindowContext:
    """Bind the post-forward empty_cache suppression window to an accumulate scope."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def __enter__(self):
        _set_post_forward_cleanup_window(False)
        entered = self._inner.__enter__()
        _STEP_STATE.accumulate_depth = _accumulate_depth() + 1
        return entered

    def __exit__(self, exc_type, exc_val, exc_tb):
        _set_post_forward_cleanup_window(False)
        _STEP_STATE.accumulate_depth = max(0, _accumulate_depth() - 1)
        try:
            return self._inner.__exit__(exc_type, exc_val, exc_tb)
        finally:
            _set_post_forward_cleanup_window(False)


def accelerator_accumulate_wrapper(original: Any, options: Mapping[str, Any]):
    del options

    @functools.wraps(original)
    def wrapped(self, *args: Any, **kwargs: Any):
        return _CleanupWindowContext(original(self, *args, **kwargs))

    return wrapped


def wan_training_forward_wrapper(original: Any, options: Mapping[str, Any]):
    del options
    frozen = False

    @functools.wraps(original)
    def wrapped(self, *args: Any, **kwargs: Any):
        import torch

        nonlocal frozen
        if not frozen:
            gc.freeze()
            frozen = True
        _set_post_forward_cleanup_window(False)
        result = original(self, *args, **kwargs)
        # tools/train.py invokes gc.collect() and torch.cuda.empty_cache() once
        # between model(data) and accelerator.backward(loss) inside accumulate().
        if (
            _accumulate_depth() > 0
            and getattr(self, "training", True)
            and torch.is_grad_enabled()
        ):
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
        if sys.exc_info()[0] is not None:
            _set_post_forward_cleanup_window(False)
            return original(*args, **kwargs)
        if _in_post_forward_cleanup_window():
            _set_post_forward_cleanup_window(False)
            return None
        return original(*args, **kwargs)

    return wrapped
