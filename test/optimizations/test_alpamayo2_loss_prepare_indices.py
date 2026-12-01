"""Loss-path regression against the frozen helper after removing index preparation."""

import copy
import hashlib
import importlib.util
import json
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

HERE = Path(__file__).resolve().parent


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


with patch("turbo_physai.engine.definitions.group", lambda *args, **kwargs: None):
    baseline = load_file("loss_prepare_frozen_baseline", HERE / "baseline_loss_only_lm_head.py")
from turbo_physai.optimizations.models.alpamayo2 import loss_only_lm_head as candidate
from test.optimizations.test_alpamayo2_loss_only_lm_head import ToyModel, reference


@pytest.fixture(autouse=True)
def cpu_fixture(monkeypatch):
    monkeypatch.setattr(reference, "fuse_traj_tokens", lambda history, future, ids, traj, config: ids)


def batch(case):
    ids = torch.tensor([[0, 2, 1, 0, 4, 1, 8, 9, 2, 3]])
    mask = torch.tensor([[False] * 6 + [True] * 4])
    if case == "future_only":
        ids = torch.tensor([[0, 2, 1, 0, 4, 1, 8, 9, 6, 7]])
    elif case == "other_only":
        ids = torch.tensor([[0, 2, 1, 0, 4, 1, 2, 3, 4, 5]])
    elif case == "multi_sparse":
        ids = torch.cat([ids, torch.tensor([[0, 3, 1, 0, 2, 9, 2, 8, 3, 7]])])
        mask = torch.tensor([[False] * 6 + [True, False, True, True],
                             [False] * 5 + [True, False, True, True, False]])
    elif case == "dense":
        mask.fill_(True)
    elif case == "empty_mask":
        mask.fill_(False)
    elif case == "first_only":
        mask.fill_(False)
        mask[:, 0] = True
    elif case != "mixed":
        raise ValueError(case)
    return {"tokenized_data": {"input_ids": ids}, "traj_data": {}, "labels_mask": mask}


def compare_current_baseline(case, cap):
    torch.manual_seed(11)
    oracle_model = ToyModel()
    oracle_model.config.logit_cap = cap
    subject_model = copy.deepcopy(oracle_model)
    original = reference.TrainableAlpamayo2Super.forward
    expected = baseline.forward_wrapper(original, {})(
        oracle_model, **batch(case), _turbo_loss_only_logits=True)
    actual = candidate.forward_wrapper(original, {})(subject_model, **batch(case))
    for field in ("loss", "future_traj_ce", "others_ce"):
        a, b = getattr(actual, field), getattr(expected, field)
        torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-12)
        assert a.dtype == b.dtype and a.requires_grad == b.requires_grad
    assert actual.logits is None
    if expected.loss.requires_grad:
        expected.loss.backward()
        actual.loss.backward()
    for name, parameter in subject_model.named_parameters():
        expected_grad = dict(oracle_model.named_parameters())[name].grad
        assert (parameter.grad is None) == (expected_grad is None), name
        if parameter.grad is not None:
            torch.testing.assert_close(parameter.grad, expected_grad, rtol=1e-12, atol=1e-12, msg=name)
    return actual


@pytest.mark.parametrize("case", ["mixed", "future_only", "other_only", "multi_sparse", "dense", "empty_mask", "first_only"])
@pytest.mark.parametrize("cap", [0.0, 2.5])
def test_simplified_loss_matches_frozen_baseline(case, cap):
    compare_current_baseline(case, cap)


@pytest.mark.parametrize("value", [False, True])
def test_removed_experimental_option_is_rejected(value):
    with pytest.raises(ValueError, match="does not support options"):
        candidate.forward_wrapper(reference.TrainableAlpamayo2Super.forward,
                                  {"prepare_loss_indices": value})


def test_loss_uses_fused_labels_not_input_placeholders(monkeypatch):
    def fused(history, future, ids, traj, config):
        result = ids.clone()
        result[:, -2:] = torch.tensor([8, 9])
        return result
    monkeypatch.setattr(reference, "fuse_traj_tokens", fused)
    actual = compare_current_baseline("other_only", 2.5)
    assert actual.future_traj_ce.item() > 0 and actual.others_ce.item() > 0


def test_frozen_baseline_is_unchanged():
    manifest = json.loads((HERE / "source_manifest.json").read_text())
    assert hashlib.sha256((HERE / "baseline_loss_only_lm_head.py").read_bytes()).hexdigest() == manifest["baseline_helper_sha256"]
