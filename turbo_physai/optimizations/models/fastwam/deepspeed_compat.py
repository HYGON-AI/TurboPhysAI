# Copyright (c) 2026 The FastWAM Authors
# SPDX-License-Identifier: MIT
# Adapted for TurboPhysAI: package imports, lazy compilation and legacy API compatibility.
# See third_party/licenses/FastWAM-MIT.txt and THIRD_PARTY_NOTICES.md.

"""Scoped integration of the retained ZeRO performance improvements.

Cache backward hook counts and compile the original gradient-norm method.
Gradient reduction, scaling and optimizer math stay in DeepSpeed.
"""

import ast
import inspect
import logging
import os
import textwrap
import threading
from contextlib import contextmanager

logger = logging.getLogger(__name__)
_hook_lock = threading.RLock()

_ORIGINAL_HOOK = """
def grad_handling_hook(*notneeded):
    self.reenter_backward_if_needed()
    self.process_gradients(param, i)
    current_expected = count_used_parameters_in_backward(all_params_requiring_grad)
    self.update_hook_state_and_maybe_run_epilogue(current_expected)
"""


def _refresh_hook_count(state):
    # Match upstream BackwardHookStateManager.should_refresh_expected_hook_count.
    # Evaluate BEFORE re-entering backward: re-entry changes active_depth.
    return state.hooks_fired_this_backward == 0 or (
        state.remaining_grad_acc_hooks == 0
        and state.backward_active_depth == 0
        and state.backward_seen_this_step
    )


def _build_hook(original):
    source = textwrap.dedent(inspect.getsource(original))
    if "should_refresh_expected_hook_count" in source:
        return None
    tree = ast.parse(source)
    hooks = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "grad_handling_hook"
    ]
    expected = ast.parse(textwrap.dedent(_ORIGINAL_HOOK)).body[0]
    if len(hooks) != 1 or ast.dump(hooks[0]) != ast.dump(expected):
        return None
    hook = hooks[0]
    guard = ast.parse("refresh_expected = _fastwam_refresh_hook_count(self._backward_hook_state)").body[0]
    cached = ast.parse("current_expected = self._max_expected_hooks_seen").body[0]
    assignment = hook.body[2]
    hook.body = [
        guard,
        *hook.body[:2],
        ast.If(test=ast.Name(id="refresh_expected", ctx=ast.Load()), body=[assignment], orelse=[cached]),
        hook.body[3],
    ]
    ast.fix_missing_locations(tree)
    namespace = dict(original.__globals__)
    namespace["_fastwam_refresh_hook_count"] = _refresh_hook_count
    # Use readable generated source for tracebacks, profiler stacks and audits.
    import linecache

    filename = "<fastwam-deepspeed-hook-count-fix>"
    generated = ast.unparse(tree) + "\n"
    linecache.cache[filename] = (len(generated), None, generated.splitlines(True), filename)
    exec(compile(generated, filename, "exec"), namespace)
    return namespace[original.__name__]


@contextmanager
def zero_hook_scope(stage):
    """Install the inspected hook only while this thread constructs ZeRO."""
    if stage not in (1, 2):
        yield
        return

    import deepspeed

    if deepspeed.__version__ != "0.18.5":
        yield
        return

    from deepspeed.runtime.zero.stage_1_and_2 import DeepSpeedZeroOptimizer

    cls = DeepSpeedZeroOptimizer
    with _hook_lock:
        original = getattr(cls, "create_gradient_handling_hooks", None)
        try:
            patched = _build_hook(original)
        except (OSError, TypeError, SyntaxError) as exc:
            logger.warning("Cannot inspect ZeRO hook, keeping original: %s", exc)
            patched = None
        if patched is None:
            yield
            return

        owner = threading.get_ident()

        def create_hooks(self, *args, **kwargs):
            fn = patched if threading.get_ident() == owner else original
            return fn(self, *args, **kwargs)

        cls.create_gradient_handling_hooks = create_hooks
        try:
            yield
        finally:
            cls.create_gradient_handling_hooks = original


def compile_zero_grad_norm(optimizer):
    """Compile only the prepared optimizer, leaving the class untouched."""
    if optimizer is None or os.getenv("TURBO_PHYSAI_DISABLE_TORCH_COMPILE") == "1":
        return
    import deepspeed

    if deepspeed.__version__ != "0.18.5":
        return
    from deepspeed.runtime.zero.stage_1_and_2 import DeepSpeedZeroOptimizer

    if not isinstance(optimizer, DeepSpeedZeroOptimizer):
        return
    method = getattr(optimizer, "get_grad_norm_direct", None)
    if callable(method) and not hasattr(method, "_torchdynamo_orig_callable"):
        import torch

        optimizer.get_grad_norm_direct = torch.compile(method, mode="max-autotune-no-cudagraphs")
