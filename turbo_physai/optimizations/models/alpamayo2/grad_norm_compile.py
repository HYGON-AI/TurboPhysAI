# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Compile the existing Stage3 L2 norm method; retain its precision and collectives."""

from functools import wraps
import os


def supports_grad_norm(*args, **kwargs):
    # The deployed DeepSpeed NVTX entry exposes (*args, **kwargs).
    optimizer = args[0] if args else kwargs['self']
    gradients = args[1] if len(args) > 1 else kwargs['gradients']
    norm_type = args[3] if len(args) > 3 else kwargs.get('norm_type', 2)
    return float(norm_type) == 2 and optimizer.model_parallel_rank == 0 and bool(gradients)


def compile_grad_norm(original, options):
    import torch

    def backend(gm, example_inputs):
        with torch._inductor.config.patch({
            'emulate_precision_casts': True, 'triton.cudagraphs': False,
            'max_autotune': False, 'coordinate_descent_tuning': False,
        }):
            return torch._inductor.compile(gm, example_inputs)

    compiled = None

    @wraps(original)
    def wrapped(self, gradients, params, norm_type=2):
        nonlocal compiled
        if os.environ.get('TURBO_PHYSAI_DISABLE_TORCH_COMPILE') == '1':
            return original(self, gradients, params, norm_type)
        if compiled is None:
            compiled = torch.compile(original, backend=backend, fullgraph=False, dynamic=False)
        return compiled(self, gradients, params, norm_type)

    return wrapped
