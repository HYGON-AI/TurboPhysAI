# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""FastWAM launcher and ZeRO integration without a distributed runtime."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from turbo_physai.optimizations.models.fastwam import deepspeed_compat as compat
from turbo_physai.optimizations.models.fastwam.async_param_gather import AsyncParameterGather


@pytest.fixture
def zero(monkeypatch):
    class Optimizer:
        def create_gradient_handling_hooks(self):
            param, i, all_params_requiring_grad = None, 0, []
            count_used_parameters_in_backward = len

            def grad_handling_hook(*notneeded):
                self.reenter_backward_if_needed()
                self.process_gradients(param, i)
                current_expected = count_used_parameters_in_backward(all_params_requiring_grad)
                self.update_hook_state_and_maybe_run_epilogue(current_expected)

            return grad_handling_hook

        def get_grad_norm_direct(self):
            return 1

    ds = SimpleNamespace(__version__="0.18.5")
    monkeypatch.setitem(sys.modules, "deepspeed", ds)
    monkeypatch.setitem(sys.modules, "deepspeed.runtime.zero.stage_1_and_2",
                        SimpleNamespace(DeepSpeedZeroOptimizer=Optimizer))
    return ds, Optimizer


def test_grad_norm_compile_is_optional_and_instance_local(zero, monkeypatch):
    import torch

    _, cls = zero
    opt = cls()
    with patch.object(torch, "compile", return_value=lambda: 2) as compile_fn:
        monkeypatch.setenv("TURBO_PHYSAI_DISABLE_TORCH_COMPILE", "1")
        compat.compile_zero_grad_norm(opt)
        compile_fn.assert_not_called()
        assert opt.get_grad_norm_direct() == 1
        monkeypatch.setenv("TURBO_PHYSAI_DISABLE_TORCH_COMPILE", "0")
        compat.compile_zero_grad_norm(opt)
        compile_fn.assert_called_once()
        assert opt.get_grad_norm_direct() == 2
        assert cls().get_grad_norm_direct() == 1


def test_zero_hook_restored_on_prepare_failure(zero):
    _, cls = zero
    original = cls.create_gradient_handling_hooks
    opt = cls()
    seen = []
    opt.reenter_backward_if_needed = lambda: None
    opt.process_gradients = lambda param, i: None
    opt.update_hook_state_and_maybe_run_epilogue = seen.append
    opt._max_expected_hooks_seen = 7
    opt._backward_hook_state = SimpleNamespace(hooks_fired_this_backward=1, remaining_grad_acc_hooks=1)
    with pytest.raises(RuntimeError, match="prepare failed"):
        with compat.zero_hook_scope(1):
            hook = opt.create_gradient_handling_hooks()
            raise RuntimeError("prepare failed")
    assert cls.create_gradient_handling_hooks is original
    hook()
    opt.create_gradient_handling_hooks()()
    assert seen == [7, 0]


def test_unknown_zero_hook_keeps_original(zero):
    _, cls = zero
    cls.create_gradient_handling_hooks = cls.get_grad_norm_direct
    original = cls.create_gradient_handling_hooks
    with compat.zero_hook_scope(2):
        assert cls.create_gradient_handling_hooks is original


def test_unknown_deepspeed_keeps_native_methods(zero, monkeypatch):
    ds, cls = zero
    ds.__version__ = "0.18.7"
    monkeypatch.delenv("TURBO_PHYSAI_DISABLE_TORCH_COMPILE", raising=False)
    opt = cls()
    original = cls.create_gradient_handling_hooks
    with compat.zero_hook_scope(1):
        assert cls.create_gradient_handling_hooks is original
        compat.compile_zero_grad_norm(opt)
        assert opt.get_grad_norm_direct.__func__ is cls.get_grad_norm_direct
        assert AsyncParameterGather.try_create(SimpleNamespace(optimizer=opt), None) is None


def test_unrecognized_step_preserves_synchronous_gather(zero):
    _, cls = zero
    opt = cls()
    opt.partition_gradients = opt.cpu_offload = False
    opt.real_dp_process_group = [object()]
    opt.step = opt.get_grad_norm_direct
    original = opt.step
    model = SimpleNamespace(vae=SimpleNamespace(parameters=lambda: []), _wait_for_parameter_sync=lambda: None)
    assert AsyncParameterGather.try_create(SimpleNamespace(optimizer=opt), model) is None
    assert opt.step is original
    assert not hasattr(model, "_parameter_sync_waiter")


@pytest.mark.skipif(os.name != "posix" or not shutil.which("bash"), reason="requires Bash")
@pytest.mark.parametrize("overrides", [[], ["model.action_scheduler.train_shift=3.0"]])
def test_launcher_preserves_task_schedule(tmp_path, overrides):
    script = Path(__file__).resolve().parents[2] / "model_examples/FastWAM/train_zero1.sh"
    cli = tmp_path / "turbo-physai"
    cli.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n', encoding="utf-8")
    cli.chmod(0o755)
    result = subprocess.run(
        ["bash", str(script), "8", "task=libero_uncond_2cam224_1e-4", *overrides],
        cwd=tmp_path, env=dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}"),
        check=True, text=True, capture_output=True,
    )
    args = result.stdout.splitlines()
    assert "scripts/train.py" in args
    assert [arg for arg in args if "action_scheduler" in arg] == overrides
