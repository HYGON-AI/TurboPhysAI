# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Bound outstanding text-layer work on the stream consuming ZeRO-3 parameters."""

from collections import defaultdict, deque
from functools import wraps

import torch


_lib = torch.library.Library("turbo_physai", "FRAGMENT")
_lib.define("alpamayo2_stage2_kv_pace(Tensor(a) x, int projection) -> Tensor(a)")
_queues = defaultdict(deque)


def _pace(x, projection):
    stream = torch.cuda.current_stream(x.device)
    pending = _queues[stream]
    if len(pending) == 2:
        pending.popleft().synchronize()
    pending.append(stream.record_event())
    return x


_lib.impl("alpamayo2_stage2_kv_pace", _pace, "CUDA")
_lib.impl("alpamayo2_stage2_kv_pace", lambda x, projection: x, "Meta")


def zero3_condition(original_compiler, dc_compiler, z3_partition, graph_id, graph_param_manager, bwd):
    from .compile_main import disabled

    return z3_partition and not bwd and not disabled()


def _insert_pacing(gm):
    projection = 0
    for node in gm.graph.find_nodes(op="call_function", target=torch.ops.aten.mm.default):
        x, weight = node.args
        a, b = x.meta["val"], weight.meta["val"]
        if not (a.is_cuda and a.dtype == b.dtype == torch.bfloat16
                and b.shape == (5120, 1024) and b.stride(0) == 1):
            continue
        with gm.graph.inserting_before(node):
            # Distinguish K and V without adding a ZeRO-3 consumer of the weight.
            paced = gm.graph.call_function(torch.ops.turbo_physai.alpamayo2_stage2_kv_pace.default, (x, projection))
            paced.meta["val"] = a
        node.args = (paced, weight)
        projection += 1
    if projection:
        gm.recompile()


def compiler_wrapper(original, options):
    @wraps(original)
    def wrapped(original_compiler, dc_compiler, z3_partition, graph_id, graph_param_manager, bwd):
        @wraps(dc_compiler)
        def schedule(gm, fake_inputs):
            _insert_pacing(gm)
            return dc_compiler(gm, fake_inputs)

        return original(original_compiler, schedule, z3_partition, graph_id, graph_param_manager, bwd)
    return wrapped
