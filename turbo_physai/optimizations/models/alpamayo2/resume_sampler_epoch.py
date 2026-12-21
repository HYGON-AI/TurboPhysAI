# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Preserve the sampler epoch when Trainer skips batches after a restart."""

from functools import wraps

from . import stage1_condition


@stage1_condition
def supports_sampler_epoch(dataloader, num_batches=0):
    return (num_batches > 0 and hasattr(dataloader, "iteration")
            and callable(getattr(dataloader, "set_epoch", None)))


def skip_first_batches_wrapper(original, options):
    @wraps(original)
    def wrapped(dataloader, num_batches=0):
        # Accelerate creates a new loader whose iteration starts at zero.
        epoch = dataloader.iteration
        skipped = original(dataloader, num_batches)
        if not callable(getattr(skipped, "set_epoch", None)):
            raise RuntimeError("Cannot restore sampler epoch on the resumed DataLoader")
        skipped.set_epoch(epoch)
        return skipped

    return wrapped
