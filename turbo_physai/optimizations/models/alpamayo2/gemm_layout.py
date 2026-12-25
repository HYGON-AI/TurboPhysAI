# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Stage 1 BF16 GEMM layouts for single-sample text and LM head graphs."""

from functools import wraps

import torch

from . import stage1_condition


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


_lib.impl("alpamayo2_layout_mm", _layout_mm, "CUDA")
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


@stage1_condition
def single_sample_condition(kwargs, *, z3_partition, real_inputs, **options):
    from .compile_main import disabled

    # Only the unflattened [batch, sequence, hidden] input identifies the batch.
    # DeepCompile shares this decision between the forward and backward graphs.
    if not z3_partition or disabled():
        return False
    batches = [x.shape[0] for x in real_inputs if isinstance(x, torch.Tensor)
               and x.ndim == 3 and x.dtype == torch.bfloat16 and x.shape[2] == 5120]
    return bool(batches) and all(batch == 1 for batch in batches)


def compiler_wrapper(original, options):
    def with_layout(dc_compiler, bwd):
        @wraps(dc_compiler)
        def schedule(gm, fake_inputs):
            _rewrite(gm, bwd)
            return dc_compiler(gm, fake_inputs)

        return schedule

    @wraps(original)
    def wrapped(kwargs, *, make_fw_graph, make_bw_graph, **params):
        return original(kwargs, make_fw_graph=with_layout(make_fw_graph, False),
                        make_bw_graph=with_layout(make_bw_graph, True), **params)
    return wrapped
