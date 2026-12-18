# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for shared ordered FSDP2 collective stream helpers."""

from __future__ import annotations

from contextlib import contextmanager
import types

import pytest

torch = pytest.importorskip("torch")

from turbo_physai.optimizations.common.pytorch import (  # noqa: E402
    fsdp_ordered_comm as foc,
)


class _FakeStream:
    def __init__(self, name, events):
        self.name = name
        self.events = events

    def wait_stream(self, other):
        self.events.append((self.name, "wait", other.name))


def _install_fake_cuda_streams(monkeypatch):
    events = []
    created = []
    active = []
    caller = _FakeStream("caller", events)

    def fake_current_stream(device=None):
        del device
        return active[-1] if active else caller

    @contextmanager
    def fake_device(index):
        events.append(("device", index))
        yield

    @contextmanager
    def fake_stream_ctx(stream):
        active.append(stream)
        events.append(("enter", stream.name))
        try:
            yield
        finally:
            active.pop()
            events.append(("exit", stream.name))

    def fake_stream_cls(device=None):
        s = _FakeStream(f"group_stream_{len(created)}_dev{device}", events)
        created.append(s)
        return s

    foc.reset_group_streams()
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "current_stream", fake_current_stream)
    monkeypatch.setattr(torch.cuda, "device", fake_device)
    monkeypatch.setattr(torch.cuda, "stream", fake_stream_ctx)
    monkeypatch.setattr(torch.cuda, "Stream", fake_stream_cls)
    return events, created, active


def test_ordered_collectives_share_canonical_stream_per_group(monkeypatch):
    events, created, active = _install_fake_cuda_streams(monkeypatch)
    seen = []

    monkeypatch.setattr(
        foc.dist,
        "all_gather_into_tensor",
        lambda out, inp, group, async_op=False: seen.append(
            ("ag", active[-1].name, group, async_op)
        ),
    )
    monkeypatch.setattr(
        foc.dist,
        "reduce_scatter_tensor",
        lambda out, inp, group, op, async_op=False: seen.append(
            ("rs", active[-1].name, group, op, async_op)
        ),
    )
    monkeypatch.setattr(
        foc.dist,
        "all_reduce",
        lambda tensor, op, group, async_op=False: seen.append(
            ("ar", active[-1].name, group, op, async_op)
        ),
    )

    ag = foc.OrderedAllGather()
    rs = foc.OrderedReduceScatter()
    buf_in = ag.allocate((4,), dtype=torch.float32, device=torch.device("cpu"))
    buf_out = rs.allocate((4,), dtype=torch.float32, device=torch.device("cpu"))

    ag(buf_out, buf_in, group="pg_a", async_op=True)
    rs(buf_out, buf_in, group="pg_a", op=foc.dist.ReduceOp.SUM, async_op=False)
    foc.ordered_all_reduce(buf_in, group="pg_b", async_op=True)

    assert len(created) == 2
    assert seen == [
        ("ag", "group_stream_0_dev0", "pg_a", True),
        ("rs", "group_stream_0_dev0", "pg_a", foc.dist.ReduceOp.SUM, False),
        ("ar", "group_stream_1_dev0", "pg_b", foc.dist.ReduceOp.SUM, True),
    ]
    # Caller -> canonical stream wait, enter stream, exit stream, canonical -> caller wait.
    assert ("group_stream_0_dev0", "wait", "caller") in events
    assert ("caller", "wait", "group_stream_0_dev0") in events


def test_materialize_dtensor_norm_orders_partial_and_rejects_unexpected(monkeypatch):
    events, created, active = _install_fake_cuda_streams(monkeypatch)
    reduced_on = []

    class FakePartial(foc.Partial):
        def _reduce_value(self, tensor, mesh, mesh_dim):
            reduced_on.append((mesh_dim, active[-1].name))
            return tensor * 2.0

    fake_mesh = types.SimpleNamespace(get_group=lambda dim: f"mesh_pg_{dim}")
    norm = types.SimpleNamespace(
        to_local=lambda: torch.tensor(3.0),
        device_mesh=fake_mesh,
        placements=(foc.Replicate(), FakePartial()),
    )

    result = foc.materialize_dtensor_norm(norm)
    assert result.item() == pytest.approx(6.0)
    assert len(created) == 1
    assert reduced_on == [(1, "group_stream_0_dev0")]
    assert ("caller", "wait", "group_stream_0_dev0") in events

    bad_norm = types.SimpleNamespace(
        to_local=lambda: torch.tensor(1.0),
        device_mesh=fake_mesh,
        placements=(object(),),
    )
    with pytest.raises(RuntimeError, match="Unexpected gradient norm DTensor placement"):
        foc.materialize_dtensor_norm(bad_norm)
