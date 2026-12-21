# Copyright (c) Microsoft Corporation.
# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
# Modified by Hygon.

"""Declared DeepCompile compatibility targets; no hidden global replacements."""
from functools import wraps
from importlib import import_module

from .compile_main import active, enabled_only


def fake_tensor_condition(e=None, tensor=None, *args, **kwargs):
    # The two targets receive (e, tx) and (self, tensor), respectively.
    return active() and (hasattr(e, "ds_id") or hasattr(tensor, "ds_id"))


@enabled_only
def activate_fake_compat_wrapper(original, options):
    @wraps(original)
    def wrapped():
        # Turbo owns the Torch targets. DeepSpeed releases the Dynamo config.
        return None
    return wrapped


def fake_record_wrapper(original, options):
    @wraps(original)
    def wrapped(e, tx, *, source, **kwargs):
        import torch
        ds = import_module('deepspeed.compile.patch_fake_tensor')
        dummy = ds.wrap_if_ds_param(e)
        result = original(dummy, tx, source=source, **kwargs)
        if tracing := torch._guards.TracingContext.try_get():
            tracing.tensor_to_context[e] = tracing.tensor_to_context.pop(dummy)
        if source is not None:
            size, stride = ds._get_guard_sizes_strides(e)
            tx.output.input_source_to_sizes_strides[source] = {'size':size, 'stride':stride}
        return result
    return wrapped

def tensor_match_condition(self, guard, value=None):
    if not active():
        return False
    ds = import_module('deepspeed.compile.patch_fake_tensor')
    param = ds._resolve_zero3_guarded_value(self, guard, value)
    return hasattr(param, 'ds_id') and hasattr(param, 'ds_shape')


def tensor_match_wrapper(original, options):
    @wraps(original)
    def wrapped(self, guard, value=None):
        ds = import_module('deepspeed.compile.patch_fake_tensor')
        param = ds._resolve_zero3_guarded_value(self, guard, value)
        expected = ds._zero3_parameter_guard_metadata(param)
        def matches(p):
            return ds._matches_zero3_parameter_metadata(p, expected)
        code = f'DeepCompile ZeRO-3 semantic parameter ds_id={expected[-2]} shape={expected[-1]}'
        manager = self.get_guard_manager(guard)
        verbose = ds.get_verbose_code_parts(code, guard)
        manager.add_lambda_guard(matches, verbose, guard.user_stack)
    return wrapped


def fake_from_tensor_wrapper(original, options):
    @wraps(original)
    def wrapped(self, tensor, *args, **kwargs):
        ds = import_module('deepspeed.compile.patch_fake_tensor')
        with ds.unset_fake_temporarily():
            return original(self, ds.wrap_if_ds_param(tensor), *args, **kwargs)
    return wrapped

def node_requirements_wrapper(original, options):
    from .compile_main import disabled
    if disabled():
        return original

    @wraps(original)
    def wrapped(target_node, scheduled):
        seen, ordered = set(scheduled), []
        def visit(node):
            if node in seen:
                return
            seen.add(node)
            # FX tracks inputs from both positional and keyword arguments.
            for parent in node.all_input_nodes:
                visit(parent)
            ordered.append(node)
        visit(target_node)
        return ordered
    return wrapped
