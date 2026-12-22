# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""CPU checks for the shared scheduler and training-entry adapter."""

import subprocess
import sys
from textwrap import dedent
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import yaml

import turbo_physai
import turbo_physai.engine as engine
from turbo_physai.engine.config.generation_record import verify_generated
from turbo_physai.engine.config.generator import generate_to_file
from turbo_physai.optimizations.common.pytorch import gc_freeze as common


@pytest.fixture
def collector(monkeypatch):
    collector = Mock()
    monkeypatch.setattr(common, "gc", collector)
    return collector


@pytest.mark.parametrize(("options", "expected"), [
    ({}, [0]),
    ({"mode": "startup"}, [0]),
    ({"mode": "warmup", "warmup_steps": 3}, [3]),
    ({"mode": "warmup", "warmup_steps": [1, 2, 4]}, [1, 2, 4]),
    ({"mode": "warmup", "warmup_steps": (0, 3)}, [0, 3]),
    ({"mode": "periodic", "freeze_interval": 2}, [2, 4, 6]),
])
def test_schedule(collector, options, expected):
    schedule = common.GCFreezeSchedule(options)
    assert not collector.mock_calls
    observed = [n for n in range(7) for _ in range(2) if schedule.advance(n)]
    assert observed == expected
    assert collector.freeze.call_count == len(expected)
    assert collector.collect.call_args_list == [call(2)] * len(expected)
    if options.get("mode") != "periodic":
        collector.unfreeze.assert_not_called()


def test_periodic_refresh_order(collector):
    schedule = common.GCFreezeSchedule({"mode": "periodic", "freeze_interval": 2})
    for step in (0, 2, 2, 3, 4, 4):
        schedule.advance(step, before_freeze=collector.before)
    assert collector.mock_calls == [
        call.before(), call.collect(2), call.freeze(), call.get_freeze_count(),
        call.before(), call.unfreeze(), call.collect(2), call.freeze(), call.get_freeze_count(),
    ]


@pytest.mark.parametrize("options", [
    {"mode": "startup", "collect_before_freeze": False},
    {"mode": "periodic", "freeze_interval": 1, "collect_before_freeze": False},
])
def test_explicit_collect_opt_out(collector, options):
    schedule = common.GCFreezeSchedule(options)
    for step in range(3):
        schedule.advance(step)
    collector.collect.assert_not_called()
    collector.unfreeze.assert_not_called()
    assert collector.freeze.call_count == (1 if options["mode"] == "startup" else 2)


def test_real_gc_reclaims_cycles_at_startup_and_periodic_refresh():
    # Keep process-wide freeze/unfreeze and automatic GC changes out of pytest.
    subprocess.run([sys.executable, "-c", dedent("""
        import gc
        import weakref
        from turbo_physai.optimizations.common.pytorch.gc_freeze import GCFreezeSchedule

        class Batch:
            def __init__(self):
                self.cycle = self

        gc.disable()
        stale = weakref.ref(Batch())
        assert stale() is not None
        GCFreezeSchedule().advance(0)
        assert stale() is None
        gc.unfreeze()

        schedule = GCFreezeSchedule({"mode": "periodic", "freeze_interval": 2})
        schedule.advance(0)
        refs = []
        for step in (2, 4, 6):
            batch = Batch()
            refs.append(weakref.ref(batch))
            schedule.advance(step)
            del batch
            gc.collect(2)
            # The most recent batch was still live during freeze.
            assert [ref() is not None for ref in refs] == [False] * (len(refs) - 1) + [True]
        schedule.advance(8)
        assert all(ref() is None for ref in refs)
    """)], check=True)


@pytest.mark.parametrize("options", [
    {"mode": "other"}, {"mode": "startup", "freeze_interval": 2},
    {"mode": "warmup"}, {"mode": "warmup", "warmup_steps": False},
    {"mode": "warmup", "warmup_steps": 0}, {"mode": "warmup", "warmup_steps": []},
    {"mode": "warmup", "warmup_steps": [2, 1]},
    {"mode": "periodic", "freeze_interval": -1},
    {"mode": "periodic", "freeze_interval": True},
    {"mode": "periodic", "freeze_interval": 0},
    {"collect_before_freeze": "false"}, {"collect_before_freeze": None},
])
def test_invalid_recipe_fails_before_training(collector, options):
    with pytest.raises(ValueError):
        common.gc_freeze_wrapper(Mock(), options)
    assert not collector.mock_calls


def test_resume_and_order(collector):
    schedule = common.GCFreezeSchedule({"mode": "warmup", "warmup_steps": 50})
    assert schedule.advance(80, before_freeze=collector.barrier)
    assert not schedule.advance(81, before_freeze=collector.barrier)
    assert collector.mock_calls == [
        call.barrier(), call.collect(2), call.freeze(), call.get_freeze_count(),
    ]


@pytest.mark.parametrize(("initialized", "world_size", "expect_barrier"), [
    (True, 8, True),
    (True, 1, False),
    (False, 0, False),
])
def test_warmup_barrier_order(monkeypatch, collector, initialized, world_size, expect_barrier):
    dist = pytest.importorskip("torch.distributed")
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: initialized)
    monkeypatch.setattr(dist, "get_world_size", lambda: world_size)
    monkeypatch.setattr(dist, "barrier", collector.barrier)
    options = {"mode": "warmup", "warmup_steps": 50}
    schedule = common.GCFreezeSchedule(options)
    for step in range(50):
        assert not schedule.advance(step)
    assert not collector.mock_calls
    assert schedule.advance(50)
    assert not schedule.advance(50)
    assert not schedule.advance(51)
    expected = [call.barrier()] if expect_barrier else []
    assert collector.mock_calls == expected + [call.collect(2), call.freeze(), call.get_freeze_count()]


@pytest.mark.parametrize("options", [
    {"mode": "startup"},
    {"mode": "periodic", "freeze_interval": 2},
])
def test_other_modes_do_not_synchronize(monkeypatch, collector, options):
    dist = pytest.importorskip("torch.distributed")
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 8)
    monkeypatch.setattr(dist, "barrier", collector.barrier)
    schedule = common.GCFreezeSchedule(options)
    for step in range(3):
        schedule.advance(step)
    collector.freeze.assert_called_once_with()
    collector.barrier.assert_not_called()


def test_entry_fresh_per_run(collector):
    def train(self, *, token):
        collector.train()
        return token

    wrapped = common.gc_freeze_wrapper(train, {"mode": "startup", "collect_before_freeze": True})
    for _ in range(2):
        token = object()
        assert wrapped(None, token=token) is token
    assert collector.mock_calls == [
        call.collect(2), call.freeze(), call.get_freeze_count(), call.train()
    ] * 2


@pytest.mark.parametrize("fail", [False, True])
def test_optimizer_hook_is_scoped_to_training(collector, fail):
    optimizer = Mock()
    handle = optimizer.register_step_post_hook.return_value

    def train(self):
        hook = optimizer.register_step_post_hook.call_args.args[0]
        for _ in range(5):
            hook(optimizer, (), {})
        if fail:
            raise RuntimeError("training failed")
        return 123

    wrapped = common.gc_freeze_wrapper(train, {
        "mode": "periodic", "freeze_interval": 2, "collect_before_freeze": False,
    })
    trainer = SimpleNamespace(optimizer=optimizer)
    if fail:
        with pytest.raises(RuntimeError, match="training failed"):
            wrapped(trainer)
    else:
        assert wrapped(trainer) == 123
    handle.remove.assert_called_once_with()
    assert collector.freeze.call_count == 2
    collector.collect.assert_not_called()


@pytest.mark.parametrize(("options", "expected"), [
    ({"mode": "startup"}, [0]),
    ({"mode": "warmup", "warmup_steps": 2}, [2]),
    ({"mode": "periodic", "freeze_interval": 2}, [2, 4]),
    (None, []),
])
def test_recipe_only_gc_group(tmp_path, monkeypatch, collector, options, expected):
    """Exercise generation and application with no model catalog or training patch."""
    torch = pytest.importorskip("torch")
    repo = tmp_path / "model"
    repo.mkdir()

    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()

    git("init", "-q")
    git("-c", "user.name=Test", "-c", "user.email=test@example.org",
        "commit", "-qm", "baseline", "--allow-empty")
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(yaml.safe_dump({
        "metadata": {"id": "test.gc", "version": "1"},
        "model": {"name": "gc_test"},
        "optimization_modules": ["turbo_physai.optimizations.common.pytorch.catalog"],
        "optimization_groups": [
            {"id": "pytorch.gc_freeze", "enabled": options is not None, "options": options or {}},
        ],
    }))
    output = tmp_path / "optimization.yaml"
    generate_to_file(recipe, repo, git("rev-parse", "HEAD"), output)
    verify_generated(output)
    monkeypatch.chdir(repo)
    monkeypatch.setattr(engine, "_apply_called", False)
    # The engine installs a process-wide wrapper. Restore it after the test.
    base = torch.optim.Optimizer
    original = base.__init__
    monkeypatch.setattr(base, "__init__", original)
    report = turbo_physai.apply(optimization_config_path=output)
    assert report.summary["applied"] == int(options is not None)
    assert (base.__init__ is original) == (options is None)
    assert not collector.mock_calls

    step = 0
    actual = []
    collector.freeze.side_effect = lambda: actual.append(step)
    params = [torch.nn.Parameter(torch.ones(1, device="cpu")) for _ in range(2)]
    optimizers = [torch.optim.SGD([param], lr=0.1) for param in params]
    for step in range(1, 6):
        for optimizer, param in zip(optimizers, params):
            param.grad = torch.ones_like(param)
            optimizer.step()
    assert actual == expected
    for param in params:
        torch.testing.assert_close(param, torch.full_like(param, 0.5))
