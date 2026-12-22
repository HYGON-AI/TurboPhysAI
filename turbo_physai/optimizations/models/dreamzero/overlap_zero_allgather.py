# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Overlap DeepSpeed ZeRO-1/2 post-step parameter AllGather with next-step pre-DiT forward.

In DreamZero full fine-tuning with ZeRO-1/2, each rank updates its 1/N shard of
the CausalWanModel (DiT) weights in ``DeepSpeedZeroOptimizer.step()`` and then
runs a full-parameter ``all_gather_into_tensor`` (~11.2 GB for Wan2.2-5B).

The start of the next step (logging, DataLoader, and the frozen ``text_encoder``,
``vae``, and ``image_encoder`` passes) does not read any DiT parameters. By
launching the post-step parameter AllGather asynchronously on a non-default
communication stream, disabling DeepSpeed's device-wide throughput-timer
synchronization, and inserting a GPU stream wait right before ``CausalWanModel``
forward (and before checkpointing/saving), the AllGather overlaps with the next
step's frozen-encoder forward while preserving exact numerical equivalence.
"""

from __future__ import annotations

from dataclasses import dataclass
import functools
import threading
from typing import Any

import torch


@dataclass
class _PendingAllGather:
    works: list[Any]
    done_event: Any
    comm_stream: Any
    tensors: tuple[torch.Tensor, ...]


class _OverlapState(threading.local):
    def __init__(self):
        super().__init__()
        self.in_zero_step: bool = False
        self.disable_async: bool = False
        self.preferred_stream: Any = None
        self.pending: _PendingAllGather | None = None
        self.fallback_stream: Any = None


_STATE = _OverlapState()


def _get_comm_stream(preferred_stream: Any = None) -> Any:
    if preferred_stream is not None:
        return preferred_stream
    if _STATE.fallback_stream is None:
        _STATE.fallback_stream = torch.cuda.Stream()
    return _STATE.fallback_stream


def _has_pending_all_gather() -> bool:
    return _STATE.pending is not None


def wait_pending_all_gather() -> bool:
    """Ensure any in-flight async ZeRO parameter AllGather completes before current stream reads weights.

    Returns True if a pending AllGather was synchronized, False otherwise.
    """
    pending = _STATE.pending
    if pending is None:
        return False
    _STATE.pending = None

    for work in pending.works:
        work.wait()
    if pending.done_event is not None and torch.cuda.is_available():
        torch.cuda.current_stream().wait_event(pending.done_event)
    return True


def _reset_state_for_testing() -> None:
    _STATE.in_zero_step = False
    _STATE.disable_async = False
    _STATE.preferred_stream = None
    _STATE.pending = None
    _STATE.fallback_stream = None


def wrap_zero_optimizer_step(original, options):
    """Wrap DeepSpeedZeroOptimizer.step to mark the async AllGather window."""
    del options

    @functools.wraps(original)
    def step(self, *args, **kwargs):
        # Defensive guard: never start a new optimizer step while a previous
        # step's parameter AllGather is still in flight.
        wait_pending_all_gather()

        prev_in_step = _STATE.in_zero_step
        prev_stream = _STATE.preferred_stream
        _STATE.in_zero_step = True
        _STATE.preferred_stream = getattr(self, "reduction_stream", None)
        try:
            return original(self, *args, **kwargs)
        finally:
            _STATE.in_zero_step = prev_in_step
            _STATE.preferred_stream = prev_stream

    return step


def wrap_all_gather_dp_groups(original, options):
    """Wrap DeepSpeed's all_gather_dp_groups to run asynchronously on a comm stream during ZeRO step."""
    del options

    @functools.wraps(original)
    def all_gather_dp_groups(
        groups_flat,
        partitioned_param_groups,
        dp_process_group,
        start_alignment_factor,
        allgather_bucket_size,
    ):
        if (
            not _STATE.in_zero_step
            or _STATE.disable_async
            or not torch.cuda.is_available()
        ):
            wait_pending_all_gather()
            return original(
                groups_flat,
                partitioned_param_groups,
                dp_process_group,
                start_alignment_factor,
                allgather_bucket_size,
            )

        from deepspeed import comm as ds_dist

        if not ds_dist.has_all_gather_into_tensor():
            return original(
                groups_flat,
                partitioned_param_groups,
                dp_process_group,
                start_alignment_factor,
                allgather_bucket_size,
            )

        wait_pending_all_gather()

        compute_stream = torch.cuda.current_stream()
        comm_stream = _get_comm_stream(_STATE.preferred_stream)
        comm_stream.wait_stream(compute_stream)

        works: list[Any] = []
        pinned_tensors: list[torch.Tensor] = []
        try:
            with torch.cuda.stream(comm_stream):
                for group_id, (group_flat, partitioned_params) in enumerate(
                    zip(groups_flat, partitioned_param_groups)
                ):
                    pg = dp_process_group[group_id]
                    dp_world_size = ds_dist.get_world_size(group=pg)
                    if dp_world_size == 1:
                        continue
                    partition_id = ds_dist.get_rank(group=pg)
                    local_shard = partitioned_params[partition_id]
                    group_flat.record_stream(comm_stream)
                    local_shard.record_stream(comm_stream)
                    work = ds_dist.all_gather_into_tensor(
                        group_flat,
                        local_shard,
                        group=pg,
                        async_op=True,
                    )
                    if work is not None:
                        works.append(work)
                    pinned_tensors.append(group_flat)
                    pinned_tensors.append(local_shard)

                if works or pinned_tensors:
                    done_event = torch.cuda.Event()
                    done_event.record(comm_stream)
                    _STATE.pending = _PendingAllGather(
                        works=works,
                        done_event=done_event,
                        comm_stream=comm_stream,
                        tensors=tuple(pinned_tensors),
                    )
        except Exception:
            for work in works:
                work.wait()
            _STATE.pending = None
            raise

        return None

    return all_gather_dp_groups


def wrap_deepspeed_engine_step(original, options):
    """Disable device-wide throughput-timer synchronization in DeepSpeedEngine.step."""
    del options

    @functools.wraps(original)
    def step(self, *args, **kwargs):
        tput_timer = getattr(self, "tput_timer", None)
        timer_cfg = getattr(tput_timer, "config", None)
        if timer_cfg is not None and getattr(timer_cfg, "synchronized", False):
            timer_cfg.synchronized = False

        prev_disable = _STATE.disable_async
        if getattr(self, "quantizer", None) is not None:
            _STATE.disable_async = True
        try:
            return original(self, *args, **kwargs)
        finally:
            _STATE.disable_async = prev_disable

    return step


def wrap_wait_before_call(original, options):
    """Wait for any pending ZeRO parameter AllGather before calling the wrapped method."""
    del options

    @functools.wraps(original)
    def wrapped(*args, **kwargs):
        wait_pending_all_gather()
        return original(*args, **kwargs)

    return wrapped
