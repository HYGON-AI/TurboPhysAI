# Copyright (c) Microsoft Corporation.
# Copyright 2026 Hygon Information Technology Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Modified by Hygon.

"""Declared DeepCompile compatibility targets; no hidden global replacements."""
from functools import wraps
from importlib import import_module

_ACTIVE = False

def fake_tensor_condition(*args, **kwargs):
    from .compile_main import disabled
    return _ACTIVE and not disabled()

def activate_fake_compat_wrapper(original, options):
    from .compile_main import disabled
    if disabled():
        return original

    @wraps(original)
    def wrapped():
        global _ACTIVE
        _ACTIVE = True
        # Torch targets are installed and restored by the Engine, not here.
    return wrapped


def fake_record_wrapper(original, options):
    @wraps(original)
    def wrapped(t, *args, **kwargs):
        import torch
        ds = import_module('deepspeed.compile.patch_fake_tensor')
        dummy = ds.wrap_if_ds_param(t)
        result = original(dummy, *args, **kwargs)
        if tracing := torch._guards.TracingContext.try_get():
            tracing.tensor_to_context[t] = tracing.tensor_to_context.pop(dummy)
        source = kwargs.get('source')
        if source is not None and hasattr(t, 'ds_id'):
            tx = kwargs.get('tx') if 'tx' in kwargs else args[0]
            size, stride = ds._get_guard_sizes_strides(t)
            tx.output.input_source_to_sizes_strides[source] = {'size':size, 'stride':stride}
        return result
    return wrapped

def tensor_match_condition(self, guard, value=None):
    if not fake_tensor_condition():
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
    def wrapped(self, t, *args, **kwargs):
        ds = import_module('deepspeed.compile.patch_fake_tensor')
        with ds.unset_fake_temporarily():
            return original(self,ds.wrap_if_ds_param(t),*args,**kwargs)
    return wrapped

def node_requirements(target_node, scheduled):
    from torch.fx.node import map_arg
    scheduled,visited,result=set(scheduled),set(),[]
    def visit(node):
        if node in scheduled or node in visited:
            return
        visited.add(node)
        args=[]
        map_arg((node.args,node.kwargs),args.append)
        for arg in args:
            visit(arg)
        result.append(node)
    visit(target_node)
    return result

def node_requirements_wrapper(original, options):
    from .compile_main import disabled
    if disabled():
        return original

    @wraps(original)
    def wrapped(target_node, scheduled):
        return node_requirements(target_node,scheduled)
    return wrapped
