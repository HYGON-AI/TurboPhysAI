# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Copyright 2026 Hygon Information Technology Co., Ltd.
# Modified by Hygon.
# SPDX-License-Identifier: Apache-2.0

"""Skip unsupervised prefix logits for Stage-1 Trainer loss-only calls.

Loss construction follows alpamayo-recipes at
622f9d23ff9e4961ba8c6aac71367776cdf6b016, recipes/alpamayo2_sft/models/
trainable_alpamayo2_super.py. Full-output calls retain the original forward.
"""

from functools import wraps

from turbo_physai.engine.definitions import group, wrap


STATS = {"prepared_calls": 0, "last_term_rows": None}


def _prepared_next_token_loss(logits, indices, labels, ignore_index):
    import torch

    if labels.numel() == 0:
        return torch.tensor(0.0, device=labels.device)
    shift_logits = logits[..., :-1, :][indices].contiguous().float()
    shift_labels = labels.to(shift_logits.device)
    return torch.nan_to_num(
        torch.nn.functional.cross_entropy(
            shift_logits, shift_labels, ignore_index=ignore_index, reduction="mean",
        ),
        nan=0.0,
    )


def trainer_compute_loss_wrapper(original, options):
    @wraps(original)
    def wrapped(trainer, model, inputs, return_outputs=False, *args, **kwargs):
        only_model_loss = (getattr(trainer, "compute_loss_func", None) is None
                           and getattr(trainer, "label_smoother", None) is None
                           and getattr(getattr(trainer, "args", None), "past_index", -1) < 0)
        if not return_outputs and only_model_loss and model.training and "labels_mask" in inputs:
            inputs = dict(inputs, _turbo_loss_only_logits=True)
        return original(trainer, model, inputs, return_outputs, *args, **kwargs)

    return wrapped


def forward_wrapper(original, options):
    prepare_loss_indices = options.get("prepare_loss_indices", False)

    @wraps(original)
    def wrapped(model, tokenized_data, traj_data, labels_mask=None,
                expert_skip_vlm_lm_head=False, **kwargs):
        loss_only = kwargs.pop("_turbo_loss_only_logits", False)
        eligible = (loss_only and model.training and model.training_stage == "vlm"
                    and not expert_skip_vlm_lm_head and labels_mask is not None
                    and labels_mask.ndim == 2 and labels_mask.shape[1] > 1
                    and labels_mask.shape[1] == tokenized_data["input_ids"].shape[1]
                    and getattr(model.vlm.config, "model_type", None) == "qwen3_vl")
        keep = None
        if eligible:
            # Label at s uses logits at s-1. All-false masks give first=0,
            # which retains the original full-length/empty-loss behavior.
            first = int(labels_mask[:, 1:].any(0).long().argmax().item())
            keep = labels_mask.shape[1] - first
        if keep is None or keep == labels_mask.shape[1]:
            return original(model, tokenized_data, traj_data, labels_mask,
                            expert_skip_vlm_lm_head, **kwargs)

        import torch
        from alpamayo2_sft.models.trainable_alpamayo2_super import (
            IGNORE_INDEX, Alpamayo2SuperSFTOutput, compute_next_token_loss, fuse_traj_tokens,
        )

        tokenized_data = dict(tokenized_data)
        tokenized_data["input_ids"] = fuse_traj_tokens(
            model.history_traj_tokenizer, model.future_traj_tokenizer,
            tokenized_data["input_ids"], traj_data, model.config.traj_ids,
        )
        labels = tokenized_data["input_ids"].clone()
        labels = torch.where(labels_mask, labels, IGNORE_INDEX)[:, -keep:]
        prepared = None
        if prepare_loss_indices:
            traj_mask = (
                ((labels >= model.config.traj_ids["future_id0"])
                 & (labels < model.config.traj_ids["future_id0"] + model.config.future_vocab_size))
                | (labels == model.config.traj_ids["future_start"])
                | (labels == model.config.traj_ids["future_end"])
            )
            future_indices = torch.nonzero(traj_mask[:, 1:], as_tuple=True)
            future_labels = labels[..., 1:][future_indices].contiguous()
            labels[traj_mask] = IGNORE_INDEX
            other_indices = torch.nonzero(labels[:, 1:] != IGNORE_INDEX, as_tuple=True)
            other_labels = labels[..., 1:][other_indices].contiguous()
            prepared = (future_indices, future_labels, other_indices, other_labels)
            STATS["prepared_calls"] += 1
            STATS["last_term_rows"] = {
                "future_traj": future_labels.numel(), "others": other_labels.numel(),
            }
        outputs = model.vlm(**tokenized_data, use_cache=False, logits_to_keep=keep)
        logits = outputs.logits
        cap = float(getattr(model.config, "logit_cap", 0.0))
        if cap > 0.0:
            logits = cap * torch.tanh(logits / cap)
        if prepared is None:
            traj_mask = (
                ((labels >= model.config.traj_ids["future_id0"])
                 & (labels < model.config.traj_ids["future_id0"] + model.config.future_vocab_size))
                | (labels == model.config.traj_ids["future_start"])
                | (labels == model.config.traj_ids["future_end"])
            )
            future_traj_loss = compute_next_token_loss(logits, labels, traj_mask)
        else:
            future_traj_loss = _prepared_next_token_loss(logits, prepared[0], prepared[1], IGNORE_INDEX)
        future_traj_loss *= model.config.loss_weights.get("future_traj", 1.0)
        if prepared is None:
            labels[traj_mask] = IGNORE_INDEX
            other_loss = compute_next_token_loss(logits, labels, labels != IGNORE_INDEX)
        else:
            other_loss = _prepared_next_token_loss(logits, prepared[2], prepared[3], IGNORE_INDEX)
        other_loss *= model.config.loss_weights.get("others", 1.0)
        return Alpamayo2SuperSFTOutput(
            loss=future_traj_loss + other_loss, logits=None,
            future_traj_ce=future_traj_loss.detach(), others_ce=other_loss.detach(),
        )

    return wrapped


LOSS_ONLY_LM_HEAD = group(
    "alpamayo2.loss_only_lm_head",
    wrap(
        target="alpamayo2_sft.trainer.Alpamayo2SuperTrainer.compute_loss",
        replacement="turbo_physai.optimizations.models.alpamayo2.loss_only_lm_head.trainer_compute_loss_wrapper",
    ),
    wrap(
        target="alpamayo2_sft.models.trainable_alpamayo2_super.TrainableAlpamayo2Super.forward",
        replacement="turbo_physai.optimizations.models.alpamayo2.loss_only_lm_head.forward_wrapper",
    ),
)
