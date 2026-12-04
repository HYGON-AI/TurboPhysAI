# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Pack and predivide a contiguous ZeRO-1 BF16 gradient bucket together."""

import torch
from deepspeed import comm as dist


class ScaledGradientPack:
    def __init__(self, optimizer):
        self.optimizer = optimizer
        owner_group = optimizer.dp_process_group
        self.gradient_group = getattr(optimizer, "_fastwam_gradient_group", owner_group)
        self.world_size = dist.get_world_size(group=self.gradient_group)
        self.owner_rank = dist.get_rank(group=owner_group)
        self.buffer = None
        self.packed_buckets = 0

    def __call__(self, tensor, rank_and_offsets, communication_data_type, correctness_test):
        elements = tensor.numel()
        world = self.world_size
        if (
            correctness_test
            or not tensor.is_cuda
            or tensor.dtype != torch.bfloat16
            or communication_data_type != torch.bfloat16
            or tensor.ndim != 1
            or not tensor.is_contiguous()
            or self.optimizer.sequence_parallel_size != 1
            or not self.optimizer.use_multi_rank_bucket_allreduce
            or world < 2
            or len(rank_and_offsets) < 2
            or elements > self.optimizer.reduce_bucket_size
        ):
            return False

        # Native partition slices are in bucket order. Require a full,
        # contiguous span so one pack and one AllReduce keep the native layout.
        offset = 0
        for _, start, count in rank_and_offsets:
            if start != offset or count <= 0 or int(count) != count:
                return False
            offset += int(count)
        if offset != elements:
            return False

        if self.buffer is None or self.buffer.numel() < elements:
            self.buffer = torch.empty_like(tensor)
        packed = self.buffer.narrow(0, 0, elements)
        torch.div(tensor, float(world), out=packed)
        # Preserve the predivided source values, including non-owner slices.
        tensor.copy_(packed)
        # This executes on the same reduction stream as the native path.
        # A synchronous collective orders the owner copies and scratch reuse.
        dist.all_reduce(packed, group=self.gradient_group)
        for owner, start, count in rank_and_offsets:
            if owner == self.owner_rank:
                destination = tensor.narrow(0, int(start), int(count))
                destination.copy_(packed.narrow(0, int(start), int(count)))
        self.packed_buckets += 1
        return True
