# Copyright (c) Microsoft Corporation.
# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
# Modified by Hygon.

"""Avoid only the BF16 concat before Stage3's independent FP32 gradient copy.

The fast-path cleanup follows the pinned Stage3 preparation method. Unsupported
layouts, lifetimes, or dtype pairs delegate to the complete original entry.
"""

from functools import wraps

from turbo_physai.engine.definitions import group, wrap


STATS = {"calls": 0, "fast_calls": 0, "fallback_calls": 0,
         "avoided_cat_bytes": 0, "subgroups": {}}


def _has_subgroup(groups, sub_group_id):
    return (type(sub_group_id) is int and sub_group_id >= 0
            and ((type(groups) is dict and sub_group_id in groups)
                 or (type(groups) in (list, tuple) and sub_group_id < len(groups))))


def _ordinary_dense_1d(tensor, torch, parameter=False):
    allowed = (torch.Tensor, torch.nn.Parameter) if parameter else (torch.Tensor,)
    return (type(tensor) in allowed and tensor.layout == torch.strided
            and not tensor.is_quantized and tensor.ndim == 1
            and tensor.is_contiguous() and tensor.stride() == (1,)
            and tensor.numel() > 0 and not tensor.is_conj() and not tensor.is_neg())


def _eligible(optimizer, sub_group_id, torch):
    from torch._utils import _flatten_dense_tensors

    if (getattr(optimizer, "offload_optimizer", True) is not False
            or getattr(optimizer, "swap_optimizer", True) is not False
            or type(getattr(optimizer, "gradient_accumulation_steps", None)) is not int
            or optimizer.gradient_accumulation_steps != 1
            or getattr(optimizer, "flatten", None) is not _flatten_dense_tensors
            or getattr(optimizer, "gradient_accumulation_dtype", None) != torch.bfloat16):
        return None
    groups = getattr(optimizer, "averaged_gradients", None)
    masters = getattr(optimizer, "fp32_partitioned_groups_flat", None)
    if (not _has_subgroup(groups, sub_group_id) or type(masters) not in (list, tuple)
            or sub_group_id >= len(masters)):
        return None
    gradients, master = groups[sub_group_id], masters[sub_group_id]
    pool = getattr(optimizer, "grad_partitions_flat_buffer", None)
    if (type(gradients) is not list or len(gradients) < 2
            or not _ordinary_dense_1d(pool, torch)
            or not _ordinary_dense_1d(master, torch, parameter=True)
            or pool.dtype != torch.bfloat16 or master.dtype != torch.float32
            or pool.device.type not in ("cpu", "cuda") or master.device != pool.device
            or pool.requires_grad):
        return None
    storage = pool.untyped_storage()._cdata
    pool_start, pool_end = pool.storage_offset(), pool.storage_offset() + pool.numel()
    start = None
    end = None
    for gradient in gradients:
        if (not _ordinary_dense_1d(gradient, torch) or gradient.requires_grad
                or gradient.dtype != torch.bfloat16 or gradient.device != pool.device
                or gradient.untyped_storage()._cdata != storage):
            return None
        offset = gradient.storage_offset()
        if start is None:
            start = offset
        elif offset != end:
            return None
        end = offset + gradient.numel()
    if start < pool_start or end > pool_end or end - start != master.numel():
        return None
    return pool, gradients, master, start - pool_start


def _record(optimizer, sub_group_id, fast, torch):
    """Only bounded CPU metadata; never inspect values or synchronize a device."""
    record = {"source_dtype": None, "master_dtype": None, "numel": None,
              "fast": fast, "independent_storage": None}
    groups = getattr(optimizer, "averaged_gradients", None)
    masters = getattr(optimizer, "fp32_partitioned_groups_flat", None)
    if type(sub_group_id) is int and sub_group_id >= 0:
        if _has_subgroup(groups, sub_group_id):
            gradients = groups[sub_group_id]
            if type(gradients) in (list, tuple) and gradients and type(gradients[0]) is torch.Tensor:
                record["source_dtype"] = str(gradients[0].dtype)
        if type(masters) in (list, tuple) and sub_group_id < len(masters):
            master = masters[sub_group_id]
            if type(master) in (torch.Tensor, torch.nn.Parameter):
                record.update(master_dtype=str(master.dtype), numel=master.numel())
    STATS["subgroups"][str(sub_group_id)] = record
    return record


def prepare_fp32_grad_wrapper(original, options):
    @wraps(original)
    def wrapped(optimizer, sub_group_id):
        import torch

        STATS["calls"] += 1
        eligible = _eligible(optimizer, sub_group_id, torch)
        record = _record(optimizer, sub_group_id, eligible is not None, torch)
        if eligible is None:
            STATS["fallback_calls"] += 1
            result = original(optimizer, sub_group_id)
            pool = getattr(optimizer, "grad_partitions_flat_buffer", None)
            masters = getattr(optimizer, "fp32_partitioned_groups_flat", None)
            if (type(sub_group_id) is int and type(masters) in (list, tuple)
                    and 0 <= sub_group_id < len(masters)
                    and type(pool) is torch.Tensor and pool.layout == torch.strided):
                gradient = masters[sub_group_id].grad
                if type(gradient) is torch.Tensor and gradient.layout == torch.strided:
                    record["independent_storage"] = gradient.untyped_storage()._cdata != pool.untyped_storage()._cdata
            return result

        from deepspeed.runtime.zero import stage3

        STATS["fast_calls"] += 1
        pool, gradients, master, offset = eligible
        # Keep the original rank query and the BF16 -> FP32 allocating conversion.
        stage3.dist.get_rank(group=optimizer._get_sub_group_process_group(sub_group_id))
        single_grad_partition = pool.narrow(0, offset, master.numel()).to(master.dtype)
        independent = single_grad_partition.untyped_storage()._cdata != pool.untyped_storage()._cdata
        record["independent_storage"] = independent
        if not independent:
            raise RuntimeError("BF16 to FP32 gradient conversion must allocate independent storage")
        master.grad = single_grad_partition
        STATS["avoided_cat_bytes"] += 2 * master.numel()

        # Match Stage3's original cleanup order and record the original views.
        optimizer.zero_grad(set_to_none=True)
        if not stage3.get_accelerator().is_synchronized_device():
            for gradient in filter(lambda g: stage3.get_accelerator().on_accelerator(g), gradients):
                gradient.record_stream(stage3.get_accelerator().current_stream())
        optimizer.averaged_gradients[sub_group_id] = None

    return wrapped


GRAD_FLAT_VIEW = group(
    "alpamayo2.grad_flat_view",
    wrap(
        target="deepspeed.runtime.zero.stage3.DeepSpeedZeroOptimizer_Stage3._prepare_fp32_grad_for_sub_group",
        replacement="turbo_physai.optimizations.models.alpamayo2.grad_flat_view.prepare_fp32_grad_wrapper",
    ),
    depends_on=("alpamayo2.zero3_module_compile",),
)
