# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Copyright 2026 Hygon Information Technology Co., Ltd.
# Modified by Hygon.
# SPDX-License-Identifier: Apache-2.0

"""Skip unsupervised prefix logits during Stage-1 training."""

from functools import wraps


def supports_loss_only_lm_head(self, tokenized_data, traj_data, labels_mask=None,
                               expert_skip_vlm_lm_head=False, **kwargs):
    return (self.training_stage == "vlm" and self.training
            and labels_mask is not None and not expert_skip_vlm_lm_head)


def forward_wrapper(original, options):
    if options:
        raise ValueError("alpamayo2.loss_only_lm_head does not support options")

    @wraps(original)
    def wrapped(self, tokenized_data, traj_data, labels_mask=None,
                expert_skip_vlm_lm_head=False, **kwargs):
        import torch
        from alpamayo2_sft.models.trainable_alpamayo2_super import (
            IGNORE_INDEX, Alpamayo2SuperSFTOutput, compute_next_token_loss, fuse_traj_tokens,
        )

        # A label at s uses the logit at s-1.
        first = int(labels_mask[:, 1:].any(0).long().argmax().item())
        keep = labels_mask.shape[1] - first
        tokenized_data = dict(tokenized_data)
        tokenized_data["input_ids"] = fuse_traj_tokens(
            self.history_traj_tokenizer, self.future_traj_tokenizer,
            tokenized_data["input_ids"], traj_data, self.config.traj_ids,
        )
        labels = torch.where(labels_mask, tokenized_data["input_ids"], IGNORE_INDEX)[:, -keep:]
        outputs = self.vlm(**tokenized_data, use_cache=False, logits_to_keep=keep)
        logits = outputs.logits
        cap = float(getattr(self.config, "logit_cap", 0.0))
        if cap > 0.0:
            logits = cap * torch.tanh(logits / cap)
        traj_mask = (
            ((labels >= self.config.traj_ids["future_id0"])
             & (labels < self.config.traj_ids["future_id0"] + self.config.future_vocab_size))
            | (labels == self.config.traj_ids["future_start"])
            | (labels == self.config.traj_ids["future_end"])
        )
        future_traj_loss = compute_next_token_loss(logits, labels, traj_mask)
        future_traj_loss *= self.config.loss_weights.get("future_traj", 1.0)
        labels[traj_mask] = IGNORE_INDEX
        other_loss = compute_next_token_loss(logits, labels, labels != IGNORE_INDEX)
        other_loss *= self.config.loss_weights.get("others", 1.0)
        return Alpamayo2SuperSFTOutput(
            loss=future_traj_loss + other_loss, logits=None,
            future_traj_ce=future_traj_loss.detach(), others_ce=other_loss.detach(),
        )

    return wrapped
