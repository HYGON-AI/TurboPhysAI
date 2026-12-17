# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Stage 1 BF16 GEMM layouts, applied after autograd and before ZeRO scheduling."""

from functools import wraps

import torch


# Keep native transpose copies opaque to Inductor. Lowering them as pointwise
# Triton clones costs more than the GEMM saves on BW1101.
_lib = torch.library.Library("turbo_physai", "FRAGMENT")
_lib.define("alpamayo2_layout_mm(Tensor a, Tensor b) -> Tensor")


def _layout_mm(a, b):
    # The token count is dynamic. Only pack the layouts measured on this model.
    if a.shape[0] == 155776:  # suffix LM head weight gradient
        if 128 <= a.shape[1] <= 160:
            a = a.contiguous()
    elif a.shape[0] in range(5120, 6145, 128):
        # 5376 rows favor the original K/V layout.
        if b.shape[1] == 5120 or a.shape[0] != 5376:
            b = b.contiguous()
    return torch.mm(a, b)


# Resolve the Engine-installed layout implementation on each dispatch.
_lib.impl("alpamayo2_layout_mm", lambda a, b: _layout_mm(a, b), "CUDA")
_lib.impl("alpamayo2_layout_mm", lambda a, b: a.new_empty((a.shape[0], b.shape[1])), "Meta")


def _rewrite(gm, bwd):
    changed = False
    for node in gm.graph.find_nodes(op="call_function", target=torch.ops.aten.mm.default):
        a, b = (arg.meta["val"] for arg in node.args[:2])
        if not a.is_cuda or a.dtype != torch.bfloat16 or b.dtype != torch.bfloat16:
            continue
        # Distinguish down_proj and K/V from same-size input gradients by stride.
        projection = (b.stride(0) == 1 and tuple(b.shape) in ((25600, 5120), (5120, 1024)))
        head_grad = (bwd and a.stride(0) == 1 and a.shape[0] == 155776 and b.shape[1] == 5120)
        if projection or head_grad:
            node.target = torch.ops.turbo_physai.alpamayo2_layout_mm.default
            changed = True
    if changed:
        gm.recompile()


def zero3_condition(original_compiler, dc_compiler, z3_partition, *args, **kwargs):
    return z3_partition


def compiler_wrapper(original, options):
    @wraps(original)
    def wrapped(original_compiler, dc_compiler, z3_partition, graph_id, graph_param_manager, bwd):
        @wraps(dc_compiler)
        def schedule(gm, fake_inputs):
            _rewrite(gm, bwd)
            return dc_compiler(gm, fake_inputs)

        return original(original_compiler, schedule, z3_partition, graph_id, graph_param_manager, bwd)
    return wrapped
