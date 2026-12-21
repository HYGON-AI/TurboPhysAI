# Copyright (c) Microsoft Corporation.
# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
# Modified by Hygon.

"""Declared DeepCompile compatibility targets; no hidden global replacements."""
from functools import wraps
from weakref import WeakSet

from deepspeed.compile import patch_fake_tensor as ds

from . import IS_STAGE1
from .compile_main import enabled_only

# Keep the compatibility hooks active only while DeepSpeed owns the Dynamo config.
_active_configs = WeakSet()
_previous_limit = None


def active():
    return bool(_active_configs)


@enabled_only
def static_parameter_policy_wrapper(original, options):
    @wraps(original)
    def wrapped(compile_kwargs):
        import torch

        global _previous_limit
        restore = original(compile_kwargs)
        if restore is None:
            raise RuntimeError("DeepCompile did not acquire the ZeRO-3 Dynamo configuration")
        config = torch._dynamo.config
        if not IS_STAGE1 and not _active_configs:
            _previous_limit = config.fail_on_recompile_limit_hit
        _active_configs.add(restore)
        config.force_parameter_static_shapes = True
        config.force_nn_module_property_static_shapes = True
        if not IS_STAGE1:
            config.fail_on_recompile_limit_hit = True

        def release():
            if restore not in _active_configs:
                return
            _active_configs.remove(restore)
            if not IS_STAGE1 and not _active_configs:
                config.fail_on_recompile_limit_hit = _previous_limit
            restore()

        return release

    return wrapped


@enabled_only
def skip_native_patch_wrapper(original, options):
    @wraps(original)
    def wrapped():
        # Turbo installs the three Torch targets. Do not let DeepSpeed patch them twice.
        return None
    return wrapped


def fake_tensor_condition(e, *args, **kwargs):
    return active() and hasattr(e, "ds_id")


def fake_from_tensor_condition(self, tensor, *args, **kwargs):
    return fake_tensor_condition(tensor)


def fake_record_wrapper(original, options):
    @wraps(original)
    def wrapped(e, tx, *, source, **kwargs):
        import torch

        dummy = ds.wrap_if_ds_param(e)
        result = original(dummy, tx, source=source, **kwargs)
        if tracing := torch._guards.TracingContext.try_get():
            tracing.tensor_to_context[e] = tracing.tensor_to_context.pop(dummy)
        if source is not None:
            size, stride = ds._get_guard_sizes_strides(e)
            tx.output.input_source_to_sizes_strides[source] = {"size": size, "stride": stride}
        return result
    return wrapped


def tensor_match_condition(self, guard, value=None):
    if not active():
        return False
    param = ds._resolve_zero3_guarded_value(self, guard, value)
    return hasattr(param, 'ds_id') and hasattr(param, 'ds_shape')


def tensor_match_wrapper(original, options):
    @wraps(original)
    def wrapped(self, guard, value=None):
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
        with ds.unset_fake_temporarily():
            return original(self, ds.wrap_if_ds_param(tensor), *args, **kwargs)
    return wrapped


@enabled_only
def node_requirements_wrapper(original, options):
    @wraps(original)
    def wrapped(target_node, scheduled):
        seen, ordered = set(scheduled), []
        # Iterative postorder preserves FX's positional and keyword dependency order.
        stack = [(target_node, False)]
        while stack:
            node, expanded = stack.pop()
            if expanded:
                ordered.append(node)
            elif node not in seen:
                seen.add(node)
                stack.append((node, True))
                stack.extend((parent, False) for parent in reversed(node.all_input_nodes))
        return ordered
    return wrapped
