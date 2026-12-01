"""Real CPU HfTrainer/DeepSpeed consumer tests; imports must fail if unavailable.

No AST implementation or replacement Hf class is used. The persistent-selector
test calls the installed method on real CPU Parameters; only its rank logger
is muted to avoid initializing a distributed/GPU backend for a logging branch.
"""

import copy
import importlib
import importlib.util
import inspect
import os
from pathlib import Path
import sys

import pytest
import torch
import transformers.integrations.deepspeed as hf
from deepspeed.runtime.zero.config import DeepSpeedZeroConfig
from deepspeed.runtime.zero import parameter_offload


NAME = "turbo_physai.optimizations.models.alpamayo2.remove_redundant_param_gather"
CANDIDATE_PATH = os.environ.get("ALPA_REMOVE_GATHER_CANDIDATE_PATH")
if CANDIDATE_PATH:
    SPEC = importlib.util.spec_from_file_location(NAME, Path(CANDIDATE_PATH))
    candidate = importlib.util.module_from_spec(SPEC)
    sys.modules[NAME] = candidate
    SPEC.loader.exec_module(candidate)
else:
    candidate = importlib.import_module(NAME)


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    monkeypatch.delenv("TURBO_PHYSAI_DISABLE_TORCH_COMPILE", raising=False)
    assert not torch.cuda.is_initialized(), "run this suite with HIP/CUDA visibility disabled"
    yield
    assert not torch.cuda.is_initialized(), "these tests must never initialize HIP/CUDA"


def config():
    return dict(train_batch_size=8, train_micro_batch_size_per_gpu=1,
                gradient_accumulation_steps=1, bf16={"enabled": True},
                gradient_clipping=1.0,
                zero_optimization=dict(stage=3, stage3_param_persistence_threshold=10000,
                                       stage3_prefetch_bucket_size=100000000,
                                       reduce_bucket_size=200000000,
                                       offload_optimizer={"device": "none"},
                                       offload_param={"device": "none"}))


def construct_real(monkeypatch, source):
    original = hf.HfDeepSpeedConfig.__init__
    assert original.__module__ == "transformers.integrations.deepspeed"
    assert Path(inspect.getsourcefile(original)).name == "deepspeed.py"
    seen = []
    def observed(instance, value):
        seen.append(value)
        return original(instance, value)
    wrapped = candidate.config_init_wrapper(observed, {})
    monkeypatch.setattr(hf.HfDeepSpeedConfig, "__init__", wrapped)
    actual = hf.HfTrainerDeepSpeedConfig(source)
    assert type(actual) is hf.HfTrainerDeepSpeedConfig
    assert len(seen) == 1, "actual HfTrainer construction must traverse the selected base target"
    return actual, seen


def test_actual_hf_trainer_base_and_actual_zero_config_receive_zero(monkeypatch):
    source = config()
    before = copy.deepcopy(source)
    assert "compile" not in source, "do not depend on another wrapper having installed compile config first"
    actual, seen = construct_real(monkeypatch, source)
    assert seen[0]["zero_optimization"]["stage3_param_persistence_threshold"] == 0
    expected = copy.deepcopy(before)
    expected["zero_optimization"]["stage3_param_persistence_threshold"] = 0
    assert actual.config == expected
    zero = DeepSpeedZeroConfig(**actual.config["zero_optimization"])
    assert zero.param_persistence_threshold == 0
    assert source == before


def test_actual_parameter_offload_selector_has_no_persistent_parameters(monkeypatch):
    actual, _ = construct_real(monkeypatch, config())
    zero = DeepSpeedZeroConfig(**actual.config["zero_optimization"])
    context = object.__new__(parameter_offload.DeepSpeedZeRoOffload)
    context.module = torch.nn.Linear(4, 3, device="cpu")
    for parameter in context.module.parameters():
        parameter.ds_numel = parameter.numel()
        parameter.ds_persist = False
    monkeypatch.setattr(parameter_offload, "print_rank_0", lambda *args, **kwargs: None)
    baseline = context.mark_persistent_parameters(10000, zero.model_persistence_threshold)
    assert len(baseline) == 2, "real selector must first demonstrate the old nonempty behavior"
    for parameter in context.module.parameters():
        parameter.ds_persist = False
    selected = context.mark_persistent_parameters(zero.param_persistence_threshold, zero.model_persistence_threshold)
    assert selected == [], "threshold 0 must empty the actual eager post-step gather list"
    assert all(parameter.ds_persist is False for parameter in context.module.parameters())


def test_wrapper_changes_one_field_in_an_independent_deep_copy_and_preserves_return():
    source, seen, returned = config(), [], object()
    def original(instance, value):
        seen.append(value)
        return returned
    result = candidate.config_init_wrapper(original, {})(object(), source)
    assert result is returned
    expected = copy.deepcopy(source)
    expected["zero_optimization"]["stage3_param_persistence_threshold"] = 0
    assert seen[0] == expected
    assert seen[0] is not source and seen[0]["zero_optimization"] is not source["zero_optimization"]
    assert seen[0]["bf16"] is not source["bf16"]
    assert source["zero_optimization"]["stage3_param_persistence_threshold"] == 10000


def test_original_exception_is_preserved_without_mutating_input():
    source, before, error = config(), config(), RuntimeError("original initialization failed")
    def original(instance, value):
        raise error
    with pytest.raises(RuntimeError) as caught:
        candidate.config_init_wrapper(original, {})(object(), source)
    assert caught.value is error
    assert source == before


def test_disabled_policy_delegates_the_identical_input(monkeypatch):
    monkeypatch.setenv("TURBO_PHYSAI_DISABLE_TORCH_COMPILE", "1")
    source, seen, returned = config(), [], object()
    def original(instance, value):
        seen.append(value)
        return returned
    assert candidate.config_init_wrapper(original, {})(object(), source) is returned
    assert seen == [source] and seen[0] is source


@pytest.mark.parametrize("device", ["none", "cpu"])
def test_config_wrapper_preserves_explicit_offload_settings(monkeypatch, device):
    source = config()
    source["zero_optimization"]["offload_optimizer"]["device"] = device
    source["zero_optimization"]["offload_param"]["device"] = device
    before = copy.deepcopy(source)
    actual, _ = construct_real(monkeypatch, source)
    zero = actual.config["zero_optimization"]
    assert zero["stage3_param_persistence_threshold"] == 0
    assert zero["offload_optimizer"]["device"] == device
    assert zero["offload_param"]["device"] == device
    assert source == before


@pytest.mark.parametrize("format_name", ["path", "json", "base64"])
def test_hf_trainer_accepts_supported_deepspeed_config_formats(monkeypatch, tmp_path, format_name):
    import base64
    import json

    source = config()
    before = copy.deepcopy(source)
    data = json.dumps(source)
    if format_name == "path":
        path = tmp_path / "zero3.json"
        path.write_text(data, encoding="utf-8")
        supplied = str(path)
    elif format_name == "json":
        supplied = data
    else:
        supplied = base64.urlsafe_b64encode(data.encode()).decode()
    actual, seen = construct_real(monkeypatch, supplied)
    expected = copy.deepcopy(before)
    expected["zero_optimization"]["stage3_param_persistence_threshold"] = 0
    assert seen[0] == expected
    assert actual.config == expected
    assert source == before
    if format_name == "path":
        assert json.loads(path.read_text(encoding="utf-8")) == before


def test_disabled_policy_preserves_json_path(monkeypatch, tmp_path):
    import json

    monkeypatch.setenv("TURBO_PHYSAI_DISABLE_TORCH_COMPILE", "1")
    source = config()
    path = tmp_path / "zero3.json"
    path.write_text(json.dumps(source), encoding="utf-8")
    actual, seen = construct_real(monkeypatch, str(path))
    assert seen == [str(path)]
    assert actual.config == source
