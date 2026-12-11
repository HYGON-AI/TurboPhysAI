# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Fast DeepSpeed ZeRO-1 flatten, batched grad norm, and bucket size tuning."""

from __future__ import annotations

from collections.abc import Mapping
import functools
from typing import Any


def fast_flatten_dense_tensors_wrapper(original: Any, options: Mapping[str, Any]):
    del options

    @functools.wraps(original)
    def wrapped(tensors):
        import torch

        tensors = list(tensors)
        n_tensors = len(tensors)
        if n_tensors == 0:
            return original(tensors)
        if n_tensors == 1:
            return tensors[0].contiguous().view(-1)

        first = tensors[0]
        dev = first.device
        dtype = first.dtype
        if dev.type == "cuda" and all(
            t.device == dev and t.dtype == dtype for t in tensors
        ):
            total = sum(t.numel() for t in tensors)
            flat = torch.empty(total, dtype=dtype, device=dev)
            offset = 0
            for tensor in tensors:
                numel = tensor.numel()
                if numel:
                    flat.narrow(0, offset, numel).copy_(tensor.contiguous().view(-1))
                    offset += numel
            return flat
        return original(tensors)

    return wrapped


def fast_get_grad_norm_direct_wrapper(original: Any, options: Mapping[str, Any]):
    del options

    @functools.wraps(original)
    def wrapped(self, gradients, params, norm_type=2):
        import torch
        import torch.distributed as dist

        if float(norm_type) != 2.0 or getattr(self, "has_moe_layers", False):
            return original(self, gradients, params, norm_type=norm_type)

        from deepspeed.runtime.utils import is_model_parallel_parameter

        valid_grads = []
        for grad, param in zip(gradients, params):
            if getattr(param, "ds_pipe_replicated", False):
                continue
            if is_model_parallel_parameter(param) or (self.model_parallel_rank == 0):
                valid_grads.append(grad.data.detach())

        if valid_grads:
            norms = torch._foreach_norm(valid_grads, ord=2)
            total_norm = torch.stack(norms).float().square().sum()
        else:
            total_norm = torch.tensor(0.0, dtype=torch.float32, device=self.device)

        dist.all_reduce(total_norm, op=dist.ReduceOp.SUM, group=self.dp_process_group)
        self._model_parallel_all_reduce(tensor=total_norm, op=dist.ReduceOp.SUM)
        total_norm = total_norm ** 0.5

        if getattr(self, "overflow", False):
            total_norm = torch.tensor(0.0, dtype=torch.float32, device=self.device)
        return total_norm

    return wrapped


def accelerator_zero1_buckets_wrapper(original: Any, options: Mapping[str, Any]):
    target_bucket = int(options.get("bucket_size", 200_000_000))

    @functools.wraps(original)
    def wrapped(self, *args: Any, **kwargs: Any):
        result = original(self, *args, **kwargs)
        state = getattr(self, "state", None)
        ds_plugin = getattr(state, "deepspeed_plugin", None)
        ds_cfg = getattr(ds_plugin, "deepspeed_config", None)
        if isinstance(ds_cfg, dict):
            zero_cfg = ds_cfg.get("zero_optimization")
            if isinstance(zero_cfg, dict) and zero_cfg.get("stage") == 1:
                for key in ("reduce_bucket_size", "allgather_bucket_size"):
                    current = zero_cfg.get(key)
                    if isinstance(current, (int, float)) and current < target_bucket:
                        zero_cfg[key] = target_bucket
        return result

    return wrapped
