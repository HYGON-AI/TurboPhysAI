# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Fast DeepSpeed ZeRO-1 flatten, batched grad norm, and bucket size tuning."""

from __future__ import annotations

from collections.abc import Mapping
import functools
import os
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
        total_norm = total_norm**0.5

        if getattr(self, "overflow", False):
            total_norm = torch.tensor(0.0, dtype=torch.float32, device=self.device)
        return total_norm

    return wrapped


def accelerator_zero1_buckets_wrapper(original: Any, options: Mapping[str, Any]):
    reduce_size = int(options.get("bucket_size", 200_000_000))
    gather_size = int(options.get("allgather_bucket_size", 5_000_000_000))

    @functools.wraps(original)
    def wrapped(self, *args: Any, **kwargs: Any):
        result = original(self, *args, **kwargs)
        state = getattr(self, "state", None)
        ds_plugin = getattr(state, "deepspeed_plugin", None)
        ds_cfg = getattr(ds_plugin, "deepspeed_config", None)
        if isinstance(ds_cfg, dict):
            zero_cfg = ds_cfg.get("zero_optimization")
            if isinstance(zero_cfg, dict) and zero_cfg.get("stage") == 1:
                # Accelerate can drop inline ZeRO keys before Accelerator.__init__.
                # Set them before prepare() builds the DeepSpeed engine.
                zero_cfg.update(
                    overlap_comm=os.getenv("KAIROS_DS_OVERLAP_COMM", "1") == "1",
                    contiguous_gradients=os.getenv("KAIROS_DS_CONTIGUOUS_GRADS", "0")
                    == "1",
                    reduce_scatter=os.getenv("KAIROS_DS_REDUCE_SCATTER", "1") == "1",
                    allgather_partitions=True,
                    reduce_bucket_size=int(
                        os.getenv("KAIROS_DS_REDUCE_BUCKET_SIZE", reduce_size)
                    ),
                    allgather_bucket_size=int(
                        os.getenv("KAIROS_DS_ALLGATHER_BUCKET_SIZE", gather_size)
                    ),
                )
        return result

    return wrapped


def allreduce_and_copy_wrapper(original, options):
    """Order non-contiguous ZeRO-1 buckets on the existing reduction stream.

    Keep DeepSpeed's final synchronization and partition cleanup. Never
    replace get_accelerator or suppress synchronization process-wide.
    """
    import torch

    @functools.wraps(original)
    def wrapped(
        self,
        small_bucket,
        communication_data_type,
        rank=None,
        log=None,
        divide=True,
        process_group=None,
    ):
        stream = getattr(self, "reduction_stream", None)
        if (
            os.getenv("KAIROS_DS_TRUE_OVERLAP", "1") != "1"
            or not self.overlap_comm
            or self.partition_gradients
            or self.contiguous_gradients
            or stream is None
            or rank is not None
        ):
            return original(
                self,
                small_bucket,
                communication_data_type,
                rank=rank,
                log=log,
                divide=divide,
                process_group=process_group,
            )

        stream.wait_stream(torch.cuda.current_stream())
        self._clear_previous_reduced_grads()
        with torch.cuda.stream(stream):
            for tensor in small_bucket:
                tensor.record_stream(stream)
            reduced = self.allreduce_bucket(
                small_bucket,
                communication_data_type,
                rank=None,
                log=log,
                divide=divide,
                process_group=self.dp_process_group
                if process_group is None
                else process_group,
            )
            for buf, synced in zip(small_bucket, self.unflatten(reduced, small_bucket)):
                buf.copy_(synced)

    return wrapped
