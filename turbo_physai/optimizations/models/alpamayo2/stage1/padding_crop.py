# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Trim safe left padding from Alpamayo Stage-1 training batches."""

from functools import wraps


def _trim_multiple(options):
    value = options.get("trim_train_padding_multiple", 128)
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError("trim_train_padding_multiple must be a positive integer")
    return value


class _TrimTrainPaddingCollator:
    """Pickleable CPU-only adapter; all call metadata stays with its batch."""

    def __init__(self, original, multiple):
        self.original = original
        self.multiple = multiple

    def __call__(self, samples):
        batch = self.original(samples)
        tokens = batch["tokenized_data"]
        ids, mask, labels = tokens["input_ids"], tokens["attention_mask"], batch["labels_mask"]
        leading = (~mask.bool()).sum(dim=1)
        crop = int(leading.min().item()) // self.multiple * self.multiple
        if crop == 0 or not bool(labels.any()) or bool(labels[:, :crop + 1].any()):
            return batch
        return dict(batch, tokenized_data=dict(tokens,
            input_ids=ids[:, crop:], attention_mask=mask[:, crop:]), labels_mask=labels[:, crop:])


def train_dataloader_wrapper(original, options):
    trim_multiple = _trim_multiple(options)

    @wraps(original)
    def wrapped(trainer, *args, **kwargs):
        previous_collator = trainer.data_collator
        try:
            trainer.data_collator = _TrimTrainPaddingCollator(previous_collator, trim_multiple)
            return original(trainer, *args, **kwargs)
        finally:
            trainer.data_collator = previous_collator

    return wrapped
