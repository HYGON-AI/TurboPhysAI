# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause
"""Contracts for the fixed Alpamayo2 Stage-1 training path."""

from types import MethodType, SimpleNamespace

import torch
from transformers import Trainer

from alpamayo2_sft.models.trainable_alpamayo2_super import TrainableAlpamayo2Super
from alpamayo2_sft.trainer import Alpamayo2SuperTrainer
from turbo_physai.optimizations.models.alpamayo2 import catalog, padding_crop


def test_training_loader_crops_without_a_compute_loss_marker():
    trainer = Alpamayo2SuperTrainer.__new__(Alpamayo2SuperTrainer)
    model = TrainableAlpamayo2Super.__new__(TrainableAlpamayo2Super)
    torch.nn.Module.__init__(model)
    model.training_stage = "vlm"
    model.config = SimpleNamespace(padding_side="left", traj_ids={})
    model.vlm = torch.nn.Module()
    model.vlm.config = SimpleNamespace(model_type="qwen3_vl")
    trainer.model = model
    trainer.is_in_train = True
    trainer.args = SimpleNamespace(past_index=-1)
    trainer.compute_loss_func = trainer.label_smoother = None
    trainer.compute_loss = MethodType(Trainer.compute_loss, trainer)
    ids = torch.tensor([[0] * 145 + [4] * 111])
    mask = torch.tensor([[0] * 145 + [1] * 111])
    labels = torch.tensor([[False] * 253 + [True] * 3])
    batch = {"tokenized_data": {"input_ids": ids, "attention_mask": mask,
             "pixel_values": torch.zeros(1, 8), "image_grid_thw": torch.tensor([[1, 2, 2]])},
             "traj_data": {}, "labels_mask": labels}
    original = lambda samples: batch
    trainer.data_collator = original
    make_loader = padding_crop.train_dataloader_wrapper(lambda owner: owner.data_collator,
        {"trim_train_padding_multiple": 128})
    collator = make_loader(trainer)
    cropped = collator([0])
    assert trainer.data_collator is original
    torch.testing.assert_close(cropped["tokenized_data"]["input_ids"], ids[:, 128:])
    torch.testing.assert_close(cropped["labels_mask"], labels[:, 128:])


def test_loss_only_is_single_forward_target_and_crop_declares_dependency():
    replacement, = catalog.LOSS_ONLY_LM_HEAD.replacements
    assert replacement.target == "alpamayo2_sft.models.trainable_alpamayo2_super.TrainableAlpamayo2Super.forward"
    assert replacement.runtime_condition is None
    assert "alpamayo2.loss_only_lm_head" in catalog.DATALOADER_PADDING_CROP.definition.depends_on
