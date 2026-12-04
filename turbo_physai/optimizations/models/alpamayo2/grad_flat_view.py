# Copyright (c) Microsoft Corporation.
# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
# Modified by Hygon.
# Adapted from HYGON-AI/Deepspeed-das deepspeed/runtime/zero/stage3.py
# at 0b8d6afe36f9d1e1c045449a3d16121aea4f69b3 (_prepare_fp32_grad_for_sub_group).

"""Use a contiguous BF16 gradient view before copying to the FP32 master."""

from functools import wraps


def prepare_fp32_grad_wrapper(original, options):
    @wraps(original)
    def wrapped(optimizer, sub_group_id):
        import torch
        from deepspeed.runtime.zero import stage3

        gradients = optimizer.averaged_gradients[sub_group_id]
        pool = optimizer.grad_partitions_flat_buffer
        master = optimizer.fp32_partitioned_groups_flat[sub_group_id]
        if (not gradients
                or pool.dtype != torch.bfloat16 or master.dtype != torch.float32
                or pool.device != master.device or pool.ndim != 1 or master.ndim != 1
                or not pool.is_contiguous()):
            raise RuntimeError("alpamayo2.grad_flat_view requires a contiguous BF16 pool with FP32 master")

        storage = pool.untyped_storage()._cdata
        start = gradients[0].storage_offset()
        end = start
        for gradient in gradients:
            if (gradient.dtype != pool.dtype or gradient.device != pool.device
                    or gradient.ndim != 1 or not gradient.is_contiguous()
                    or gradient.untyped_storage()._cdata != storage
                    or gradient.storage_offset() != end):
                raise RuntimeError("alpamayo2.grad_flat_view: unsupported gradient layout")
            end += gradient.numel()

        offset = start - pool.storage_offset()
        if offset < 0 or end - start != master.numel() or offset + master.numel() > pool.numel():
            raise RuntimeError("alpamayo2.grad_flat_view: gradient layout does not match the pool and master")

        # BF16 to FP32 creates the independent copy that the optimizer updates in place.
        master.grad = pool.narrow(0, offset, master.numel()).to(master.dtype)
        optimizer.zero_grad(set_to_none=True)
        accelerator = stage3.get_accelerator()
        if not accelerator.is_synchronized_device():
            for gradient in gradients:
                if accelerator.on_accelerator(gradient):
                    gradient.record_stream(accelerator.current_stream())
        optimizer.averaged_gradients[sub_group_id] = None

    return wrapped
