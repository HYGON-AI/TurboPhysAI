# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Configure Alpamayo training workers and PyTorch CPU threads."""

import os
from functools import wraps


def _positive_integer(options, name, default):
    value = options.get(name, default)
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _trim_multiple(options):
    value = options.get("trim_train_padding_multiple", 0)
    if value is None:
        return 0
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError("trim_train_padding_multiple must be a nonnegative integer or None")
    return value


def _can_trim_training(trainer):
    """Only the known Stage-1 Trainer loss-only call chain authorizes cropping."""
    from transformers import Trainer
    from alpamayo2_sft.models.trainable_alpamayo2_super import TrainableAlpamayo2Super
    from alpamayo2_sft.trainer import Alpamayo2SuperTrainer
    from turbo_physai.optimizations.models.alpamayo2 import loss_only_lm_head

    model = trainer.model
    if (type(trainer) is not Alpamayo2SuperTrainer
            or type(model) is not TrainableAlpamayo2Super
            or not getattr(trainer, "is_in_train", False)
            or model.training_stage != "vlm"
            or getattr(model.config, "padding_side", None) != "left"
            or getattr(trainer, "compute_loss_func", None) is not None
            or getattr(trainer, "label_smoother", None) is not None
            or getattr(trainer.args, "past_index", -1) >= 0
            or getattr(trainer.training_step, "__func__", None) is not Trainer.training_step):
        return False
    vlm_config = getattr(getattr(model, "vlm", None), "config", None)
    if getattr(vlm_config, "model_type", None) != "qwen3_vl":
        return False
    for config in (model.config, vlm_config):
        if any(getattr(config, name, False) for name in ("output_hidden_states", "output_attentions")):
            return False
    compute = getattr(trainer.compute_loss, "__func__", None)
    expected = loss_only_lm_head.trainer_compute_loss_wrapper(Trainer.compute_loss, {})
    return (getattr(compute, "__code__", None) is expected.__code__
            and getattr(compute, "__wrapped__", None) is Trainer.compute_loss)


class _TrimTrainPaddingCollator:
    """Pickleable CPU-only adapter; all call metadata stays with its batch."""

    def __init__(self, original, multiple, protected_ids=()):
        self.original = original
        self.multiple = multiple
        self.protected_ids = protected_ids

    def __call__(self, samples):
        import torch

        batch = self.original(samples)
        if type(batch) is not dict or set(batch) != {"tokenized_data", "traj_data", "labels_mask"}:
            return batch
        tokens = batch["tokenized_data"]
        if type(tokens) is not dict or set(tokens) != {
                "input_ids", "attention_mask", "pixel_values", "image_grid_thw"}:
            return batch
        ids, mask, labels = tokens["input_ids"], tokens["attention_mask"], batch["labels_mask"]
        if any(type(tokens[key]) is not torch.Tensor or tokens[key].device.type != "cpu"
               for key in ("pixel_values", "image_grid_thw")):
            return batch
        if (any(type(value) is not torch.Tensor or value.device.type != "cpu"
                for value in (ids, mask, labels))
                or ids.ndim != 2 or mask.shape != ids.shape or labels.shape != ids.shape
                or ids.dtype != torch.long or mask.dtype not in (torch.long, torch.bool)
                or labels.dtype != torch.bool or ids.shape[0] == 0 or ids.shape[1] < 2):
            return batch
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
    workers = _positive_integer(options, "num_workers", 2)
    trim_multiple = _trim_multiple(options)
    overrides = {"dataloader_num_workers": workers}
    if "persistent_workers" in options:
        persistent = options["persistent_workers"]
        if not isinstance(persistent, bool):
            raise ValueError("persistent_workers must be boolean")
        overrides["dataloader_persistent_workers"] = persistent

    @wraps(original)
    def wrapped(trainer, *args, **kwargs):
        previous = {name: getattr(trainer.args, name) for name in overrides}
        trim = trim_multiple and _can_trim_training(trainer)
        previous_collator = trainer.data_collator if trim else None
        for name, value in overrides.items():
            setattr(trainer.args, name, value)
        try:
            if trim:
                vlm_config = trainer.model.vlm.config
                protected = tuple(value for value in (
                    *(getattr(vlm_config, key, None) for key in
                      ("image_token_id", "video_token_id", "vision_start_token_id", "vision_end_token_id")),
                    *(getattr(trainer.model.config, "traj_ids", {}).get(key) for key in
                      ("history_pad", "future_pad"))) if isinstance(value, int))
                trainer.data_collator = _TrimTrainPaddingCollator(previous_collator, trim_multiple, protected)
            return original(trainer, *args, **kwargs)
        finally:
            if trim:
                trainer.data_collator = previous_collator
            for name, value in previous.items():
                setattr(trainer.args, name, value)

    return wrapped


def omp_threads_wrapper(original, options):
    threads = _positive_integer(options, "omp_num_threads", 4)

    @wraps(original)
    def wrapped(training_args, *args, **kwargs):
        import torch

        os.environ["OMP_NUM_THREADS"] = str(threads)
        torch.set_num_threads(threads)
        return original(training_args, *args, **kwargs)

    return wrapped
