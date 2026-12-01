# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause
"""Contracts for the fixed Alpamayo2 Stage-1 training path."""

from types import MethodType, SimpleNamespace

import torch
from transformers import Trainer

from alpamayo2_sft.models.trainable_alpamayo2_super import TrainableAlpamayo2Super
from alpamayo2_sft.trainer import Alpamayo2SuperTrainer
from turbo_physai.optimizations.models.alpamayo2 import catalog, padding_crop, qwen_regions
from turbo_physai.optimizations.models.alpamayo2.zero3_module_regions import CompileState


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


def test_attention_metadata_does_not_synchronize_for_validation(monkeypatch):
    mask = torch.tensor([[0, 0, 1, 1], [0, 1, 1, 1]])
    with monkeypatch.context() as patch:
        def forbid_bool(_):
            raise RuntimeError("tensor boolean validation introduces device synchronization")
        patch.setattr(torch.Tensor, "__bool__", forbid_bool)
        metadata = qwen_regions.prepare_text_metadata(mask)
    torch.testing.assert_close(metadata.indices, torch.tensor([2, 3, 5, 6, 7]))
    torch.testing.assert_close(metadata.cu_seqlens, torch.tensor([0, 2, 5], dtype=torch.int32))
    assert metadata.max_length == 3


def test_compile_coverage_check_runs_only_until_first_success():
    class CountingSet(set):
        calls = 0
        def __sub__(self, other):
            self.calls += 1
            return super().__sub__(other)

    model = torch.nn.Linear(2, 2)
    for i, param in enumerate(model.parameters()):
        param.ds_id = i
    state = CompileState(SimpleNamespace(module=model, global_rank=0), {})
    state.expected = CountingSet(state.expected)
    state.captured.update(state.expected)
    state.executions.update({name: 1 for name in ("encoder", "qwen", "embedding", "lm_head")})
    state.check_forward_coverage()
    state.check_forward_coverage()
    assert state.coverage_checked
    assert state.expected.calls == 1
