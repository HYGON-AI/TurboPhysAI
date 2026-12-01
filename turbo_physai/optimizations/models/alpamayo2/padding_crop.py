# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Trim safe left padding from Alpamayo Stage-1 training batches."""

from functools import wraps


def _trim_multiple(options):
    value = options.get("trim_train_padding_multiple", 0)
    if value is None:
        return 0
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError("trim_train_padding_multiple must be a nonnegative integer or None")
    return value


class _TrimTrainPaddingCollator:
    """Pickleable CPU-only adapter; all call metadata stays with its batch."""

    def __init__(self, original, multiple, protected_ids=()):
        self.original = original
        self.multiple = multiple
        self.protected_ids = protected_ids

    def __call__(self, samples):
        import torch

        batch = self.original(samples)
        tokens = batch["tokenized_data"]
        ids, mask, labels = tokens["input_ids"], tokens["attention_mask"], batch["labels_mask"]
        if not bool(((mask == 0) | (mask == 1)).all()):
            return batch
        valid = mask.bool()
        # A nonempty row of 0*1* is the complete supported left-padding contract.
        if not bool(valid[:, -1].all()) or bool((valid[:, :-1] & ~valid[:, 1:]).any()):
            return batch
        leading = (~valid).sum(dim=1)
        crop = int(leading.min().item()) // self.multiple * self.multiple
        if crop == 0 or not bool(labels.any()) or bool(labels[:, :crop + 1].any()):
            return batch
        # Do not change upstream placeholder-count/trajectory-replacement
        # behavior on malformed masked special tokens.
        if int(ids[0, 0].item()) in self.protected_ids:
            return batch
        if not bool((ids[:, :crop] == ids[0, 0]).all()):
            return batch
        return dict(batch, tokenized_data=dict(tokens,
            input_ids=ids[:, crop:], attention_mask=mask[:, crop:]), labels_mask=labels[:, crop:])


def train_dataloader_wrapper(original, options):
    trim_multiple = _trim_multiple(options)

    @wraps(original)
    def wrapped(trainer, *args, **kwargs):
        if not trim_multiple:
            return original(trainer, *args, **kwargs)
        previous_collator = trainer.data_collator
        try:
            vlm_config = trainer.model.vlm.config
            protected = tuple(value for value in (
                *(getattr(vlm_config, key, None) for key in
                  ("image_token_id", "video_token_id", "vision_start_token_id", "vision_end_token_id")),
                *(getattr(trainer.model.config, "traj_ids", {}).get(key) for key in
                  ("history_pad", "future_pad"))) if isinstance(value, int))
            trainer.data_collator = _TrimTrainPaddingCollator(previous_collator, trim_multiple, protected)
            return original(trainer, *args, **kwargs)
        finally:
            trainer.data_collator = previous_collator

    return wrapped
