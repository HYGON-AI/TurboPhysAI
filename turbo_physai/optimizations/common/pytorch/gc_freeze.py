# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Opt into Python GC freezing from a model recipe.

Add turbo_physai.optimizations.common.pytorch.catalog to optimization_modules
and select pytorch.gc_freeze in optimization_groups. For example:

    - id: pytorch.gc_freeze
      enabled: true
      options: {mode: warmup, warmup_steps: 50}

Alternatives are {mode: startup} and {mode: periodic, freeze_interval: 100}.
Use a single GC policy per process. Importing this module never freezes GC.
"""

from __future__ import annotations

import functools
import gc
from collections.abc import Callable, Mapping
from typing import Any


def freeze_gc() -> int:
    gc.freeze()
    return gc.get_freeze_count()


class GCFreezeSchedule:
    """One schedule per training run. Call advance(0) before training.

    Recipe options select startup (default), warmup with warmup_steps (a
    positive integer or increasing milestones), or periodic with a positive
    freeze_interval. Subsequent calls take the completed step number.
    By default, collect before every freeze, including step zero. From the
    second periodic freeze onward, unfreeze first so a full collection can
    reclaim cycles that became unreachable since the previous freeze.
    This affects all frozen objects in the interpreter, including those
    outside the model. Setting collect_before_freeze to false skips both
    unfreezing and collection and can retain cycles across intervals.
    """

    def __init__(self, options: Mapping[str, Any] | None = None):
        if options is not None and not isinstance(options, Mapping):
            raise ValueError("GC options must be a mapping")
        config = dict(options or {})
        mode = config.pop("mode", "startup")
        self.collect = config.pop("collect_before_freeze", True)
        if not isinstance(self.collect, bool):
            raise ValueError("collect_before_freeze must be a boolean")
        self.interval = None
        self.milestones = ()
        if mode == "startup":
            self.milestones = (0,)
        elif mode == "warmup":
            steps = config.pop("warmup_steps", None)
            steps = tuple(steps) if isinstance(steps, (list, tuple)) else (steps,)
            if (
                not steps
                or any(type(n) is not int or n < 0 for n in steps)
                or steps[-1] == 0
                or tuple(sorted(set(steps))) != steps
            ):
                raise ValueError("warmup_steps must be positive or increasing milestones")
            self.milestones = steps
        elif mode == "periodic":
            self.interval = config.pop("freeze_interval", None)
            if type(self.interval) is not int or self.interval <= 0:
                raise ValueError("freeze_interval must be a positive integer")
        else:
            raise ValueError("GC mode must be startup, warmup or periodic")
        if config:
            raise ValueError(f"unexpected GC options for {mode}: {sorted(config)}")
        self._last_step = -1
        self._has_frozen = False

    @property
    def needs_steps(self) -> bool:
        return self.interval is not None or self.milestones[-1] > self._last_step

    def advance(self, step: int, *, before_freeze: Callable[[], None] | None = None) -> bool:
        """Notify a completed step. Coalesce missed warmup milestones on resume."""
        if type(step) is not int or step < 0:
            raise ValueError("GC step must be a non-negative integer")
        if step <= self._last_step:
            return False
        if self.interval is not None:
            due = step > 0 and step % self.interval == 0
        else:
            due = any(self._last_step < n <= step for n in self.milestones)
        if due:
            if before_freeze is not None:
                before_freeze()
            if self.collect:
                if self.interval is not None and self._has_frozen:
                    gc.unfreeze()
                gc.collect(2)
            freeze_gc()
            self._has_frozen = True
        self._last_step = step
        return due


def _register_counter(optimizer, schedule: GCFreezeSchedule):
    # Each optimizer owns its counter. The shared schedule ignores duplicate
    # step numbers, so two optimizers updated together do not double the rate.
    completed = 0

    def after_step(optimizer, args, kwargs):
        nonlocal completed
        if schedule.needs_steps:
            completed += 1
            schedule.advance(completed)

    return optimizer.register_step_post_hook(after_step)


def optimizer_init_wrapper(original: Callable, options: Mapping[str, Any]) -> Callable:
    """Share one schedule across optimizers created after Group application.

    Startup is the first successful Optimizer base initialization. The step
    count is the maximum completed calls on any one optimizer in this process.
    It starts at zero even when training resumes from a saved checkpoint.
    """
    schedule = GCFreezeSchedule(options)

    @functools.wraps(original)
    def init(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        schedule.advance(0)
        if schedule.needs_steps:
            _register_counter(self, schedule)
        return result

    return init


def gc_freeze_wrapper(
    original: Callable, options: Mapping[str, Any] | None = None
) -> Callable:
    """Wrap a training entry. Step modes count completed self.optimizer steps.

    For loops that build the optimizer inside the entry or use microsteps,
    call GCFreezeSchedule.advance directly at the appropriate boundaries.
    """
    GCFreezeSchedule(options)  # Validate when the engine prepares the Group.

    @functools.wraps(original)
    def train(self, *args, **kwargs):
        schedule = GCFreezeSchedule(options)
        schedule.advance(0)
        if not schedule.needs_steps:
            return original(self, *args, **kwargs)

        handle = _register_counter(self.optimizer, schedule)
        try:
            return original(self, *args, **kwargs)
        finally:
            handle.remove()

    return train
