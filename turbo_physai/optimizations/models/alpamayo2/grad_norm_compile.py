# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Compile the existing Stage3 L2 norm method; retain its precision and collectives.

The graph counters count logical FX norm nodes, rather than device kernels.
Non-L2 and nonzero model-parallel rank paths keep the original callable.
"""

from functools import wraps
import json
import os

from turbo_physai.engine.definitions import group, wrap

STATS = {'captures': [], 'executions': 0, 'norm_executions': 0, 'calls': 0, 'last_output_dtype': None}


def compile_grad_norm(original, options):
    import torch

    def backend(gm, example_inputs):
        norm_ops = sum(node.op == 'call_method' and node.target == 'norm'
                       or node.op == 'call_function' and 'vector_norm' in str(node.target)
                       for node in gm.graph.nodes)
        with torch._inductor.config.patch({
            'emulate_precision_casts': True, 'triton.cudagraphs': False,
            'max_autotune': False, 'coordinate_descent_tuning': False,
        }):
            executable = torch._inductor.compile(gm, example_inputs)
        record = dict(rank=int(os.environ.get('RANK', '-1')), graph=len(STATS['captures'])+1, norm_ops=norm_ops,
                      nodes=len(list(gm.graph.nodes)))
        STATS['captures'].append(record)
        print('ALPA_GRAD_NORM_COMPILE '+json.dumps(record), flush=True)

        def execute(*args):
            STATS['executions'] += 1
            STATS['norm_executions'] += norm_ops
            return executable(*args)

        return execute

    compiled = torch.compile(original, backend=backend, fullgraph=False, dynamic=False)

    @wraps(original)
    def wrapped(optimizer, gradients, params, norm_type=2):
        if float(norm_type) != 2 or optimizer.model_parallel_rank != 0 or not gradients:
            return original(optimizer, gradients, params, norm_type)
        before = STATS['norm_executions']
        result = compiled(optimizer, gradients, params, norm_type)
        if STATS['norm_executions']-before < len(gradients):
            raise RuntimeError('the gradient norm loop did not execute in compiled graphs')
        STATS['calls'] += 1
        STATS['last_output_dtype'] = str(result.dtype)
        return result

    return wrapped


GRAD_NORM_COMPILE = group(
    "alpamayo2.grad_norm_compile",
    wrap(
        target="deepspeed.runtime.zero.stage3.DeepSpeedZeroOptimizer_Stage3.get_grad_norm_direct",
        replacement="turbo_physai.optimizations.models.alpamayo2.grad_norm_compile.compile_grad_norm",
    ),
    depends_on=("alpamayo2.zero3_module_compile",),
)
