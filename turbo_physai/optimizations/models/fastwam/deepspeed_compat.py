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
import textwrap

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


def apply_zero_hook_count_fix():
    """Backport the guard to the known 0.18.5 hook, once per process.

    Inspect and transform only the nested hook rather than replacing the whole
    optimizer method. Unsupported implementations fail before training starts;
    implementations already carrying the upstream guard are left untouched.
    """
    import deepspeed
    from deepspeed.runtime.zero import stage_1_and_2 as zero

    cls = zero.DeepSpeedZeroOptimizer
    original = cls.create_gradient_handling_hooks
    if getattr(original, "_fastwam_hook_count_fix", False):
        return False
    source = textwrap.dedent(inspect.getsource(original))
    if "should_refresh_expected_hook_count" in source:
        return False
    if deepspeed.__version__ != "0.18.5":
        raise RuntimeError("ZeRO hook-count fix requires the inspected DeepSpeed 0.18.5 implementation")

    tree = ast.parse(source)
    hooks = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "grad_handling_hook"
    ]
    expected = ast.parse(textwrap.dedent(_ORIGINAL_HOOK)).body[0]
    if len(hooks) != 1 or ast.dump(hooks[0]) != ast.dump(expected):
        raise RuntimeError("DeepSpeed gradient hook changed; refusing to patch an unknown implementation")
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
    patched = namespace[original.__name__]
    patched._fastwam_hook_count_fix = True
    patched._fastwam_original = original
    cls.create_gradient_handling_hooks = patched
    # Keep the installed gradient-norm compilation in the checkout as well.
    # Already compiled methods (including this container's) stay unchanged.
    import torch

    if not hasattr(cls.get_grad_norm_direct, "_torchdynamo_orig_callable"):
        cls.get_grad_norm_direct = torch.compile(cls.get_grad_norm_direct, mode="max-autotune-no-cudagraphs")

    logging.getLogger(__name__).info("Applied DeepSpeed 0.18.5 ZeRO hook-count fix; gradient math unchanged.")
    return True
