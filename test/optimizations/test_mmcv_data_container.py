# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

import sys
from dataclasses import dataclass
from types import ModuleType

import pytest

from turbo_physai.optimizations.common.mmcv.data_container import pin_memory_wrapper


torch = pytest.importorskip("torch")
from torch.utils.data._utils import pin_memory as torch_pin_memory


@dataclass
class DataContainer:
    data: object
    stack: bool = False
    padding_value: int = 0
    cpu_only: bool = False
    pad_dims: int | None = 2


@pytest.fixture
def pin_memory_calls(monkeypatch):
    mmcv_data_container = ModuleType("mmcv.parallel.data_container")
    mmcv_data_container.DataContainer = DataContainer
    monkeypatch.setitem(sys.modules, mmcv_data_container.__name__, mmcv_data_container)

    calls = []

    def pin_tensor(tensor, device=None):
        pinned = tensor.clone()
        calls.append((tensor, device, pinned))
        return pinned

    monkeypatch.setattr(torch.Tensor, "pin_memory", pin_tensor)
    monkeypatch.setattr(
        torch_pin_memory, "pin_memory", pin_memory_wrapper(torch_pin_memory.pin_memory, {})
    )
    return calls


def test_pin_memory_rebuilds_tensor_container_with_collation_options(pin_memory_calls):
    tensor = torch.tensor([1, 2])
    container = DataContainer(tensor, stack=True, padding_value=-1, pad_dims=1)

    result = torch_pin_memory.pin_memory(container, device="cuda:0")

    (source, device, pinned), = pin_memory_calls
    assert source is tensor
    assert device == "cuda:0"
    assert isinstance(result, DataContainer)
    assert result is not container
    assert result.data is pinned
    assert container.data is tensor
    assert result.stack is True
    assert result.padding_value == -1
    assert result.pad_dims == 1
    assert result.cpu_only is False


def test_pin_memory_leaves_cpu_only_container_and_its_payload_intact(pin_memory_calls):
    payload = {"value": [torch.tensor([1])]}
    container = DataContainer(payload, cpu_only=True)

    result = torch_pin_memory.pin_memory(container)

    assert result is container
    assert result.data is payload
    assert not pin_memory_calls


def test_pin_memory_recurses_through_nested_containers_and_collections(pin_memory_calls):
    tensor = torch.tensor([3])
    inner = DataContainer({"points": [tensor]}, stack=True, padding_value=7, pad_dims=3)
    outer = DataContainer(inner, pad_dims=None)
    metadata = DataContainer({"sample": torch.tensor([4])}, cpu_only=True)

    result = torch_pin_memory.pin_memory({"samples": [outer, metadata]})

    (source, _, pinned), = pin_memory_calls
    assert source is tensor
    pinned_outer, cpu_metadata = result["samples"]
    assert pinned_outer is not outer
    assert pinned_outer.stack is False
    assert pinned_outer.pad_dims is None
    pinned_inner = pinned_outer.data
    assert pinned_inner is not inner
    assert pinned_inner.data["points"][0] is pinned
    assert pinned_inner.stack is True
    assert pinned_inner.padding_value == 7
    assert pinned_inner.pad_dims == 3
    assert cpu_metadata is metadata
