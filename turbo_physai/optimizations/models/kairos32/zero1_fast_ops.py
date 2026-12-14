# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Kairos ZeRO-1/2 bucket settings and communication scheduling."""

from __future__ import annotations

from collections.abc import Mapping
import functools
import os
from typing import Any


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
            if isinstance(zero_cfg, dict):
                stage = zero_cfg.get("stage")
                override = os.getenv("KAIROS_ZERO_STAGE", "").strip()
                if override:
                    if override not in ("1", "2"):
                        raise ValueError("KAIROS_ZERO_STAGE must be 1 or 2")
                    stage = ds_plugin.zero_stage = zero_cfg["stage"] = int(override)
                if stage not in (1, 2):
                    return result
                if stage == 2:
                    # Partitioned gradients are reduced on every backward.
                    # Accelerate must not enter DeepSpeedEngine.no_sync().
                    self.gradient_state.plugin_kwargs["sync_each_batch"] = True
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
