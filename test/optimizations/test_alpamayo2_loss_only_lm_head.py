"""CPU loss/gradient and Engine dispatch contract for Stage-1 loss-only calls."""

import copy
from types import SimpleNamespace

import pytest
import torch
from torch import nn

import alpamayo2_sft.models.trainable_alpamayo2_super as reference
import turbo_physai.optimizations.models.alpamayo2.loss_only_lm_head as candidate
from turbo_physai.optimizations.models.alpamayo2 import catalog

torch.set_num_threads(1)


class ToyVLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(model_type="qwen3_vl")
        self.embedding = nn.Embedding(16, 5, dtype=torch.float64)
        self.lm_head = nn.Linear(5, 16, bias=False, dtype=torch.float64)
        self.last_keep = None

    def forward(self, input_ids, use_cache=False, logits_to_keep=0):
        self.last_keep = logits_to_keep
        hidden = self.embedding(input_ids)
        return SimpleNamespace(logits=self.lm_head(hidden[:, -logits_to_keep:, :]))


class ToyModel(nn.Module):
    forward = reference.TrainableAlpamayo2Super.forward

    def __init__(self):
        super().__init__()
        self.vlm = ToyVLM()
        self.training_stage = "vlm"
        self.history_traj_tokenizer = self.future_traj_tokenizer = None
        self.config = SimpleNamespace(
            traj_ids={"future_id0": 8, "future_start": 6, "future_end": 7},
            future_vocab_size=4, loss_weights={"future_traj": 1.3, "others": 0.8},
            logit_cap=2.5,
        )


@pytest.fixture(autouse=True)
def trajectory_fixture(monkeypatch):
    monkeypatch.setattr(reference, "fuse_traj_tokens", lambda history, future, ids, traj, config: ids)


@pytest.mark.parametrize("cap", [0.0, 2.5])
@pytest.mark.parametrize("mask", [
    [[False]*6 + [True]*4],
    [[False]*6 + [True, False, True, True]],
    [[True] + [False]*8 + [True]],
    [[False]*6 + [True]*4, [False]*8 + [True]*2],
])
def test_reference_loss_and_all_parameter_gradients(mask, cap):
    torch.manual_seed(7)
    original = ToyModel()
    original.config.logit_cap = cap
    optimized = copy.deepcopy(original)
    mask = torch.tensor(mask)
    ids = torch.tensor([[0, 2, 1, 0, 4, 1, 8, 9, 2, 3]]).expand(mask.shape[0], -1)
    inputs = {"tokenized_data": {"input_ids": ids}, "traj_data": {}, "labels_mask": mask}
    expected = original(**inputs)
    actual = candidate.forward_wrapper(reference.TrainableAlpamayo2Super.forward, {})(optimized, **inputs)
    expected.loss.backward()
    actual.loss.backward()
    for name in ("loss", "future_traj_ce", "others_ce"):
        torch.testing.assert_close(getattr(actual, name), getattr(expected, name), rtol=1e-12, atol=1e-12)
    for a, b in zip(optimized.parameters(), original.parameters()):
        torch.testing.assert_close(a.grad, b.grad, rtol=1e-12, atol=1e-12)
    first = int(mask[:, 1:].any(0).long().argmax())
    assert optimized.vlm.last_keep == ids.shape[1] - first
    assert actual.logits is None
    assert not torch.cuda.is_initialized()


def test_forward_wrapper_accepts_self_keyword():
    model = ToyModel()
    ids = torch.tensor([[0, 2, 1, 0, 4, 1, 8, 9, 2, 3]])
    mask = torch.tensor([[False]*6 + [True]*4])
    wrapped = candidate.forward_wrapper(reference.TrainableAlpamayo2Super.forward, {})
    result = wrapped(self=model, tokenized_data={"input_ids": ids}, traj_data={}, labels_mask=mask)
    assert result.logits is None and result.loss.isfinite()


def test_loss_only_group_is_declared_by_catalog():
    assert catalog.LOSS_ONLY_LM_HEAD.group_id == "alpamayo2.loss_only_lm_head"
    assert len(catalog.LOSS_ONLY_LM_HEAD.replacements) == 1
