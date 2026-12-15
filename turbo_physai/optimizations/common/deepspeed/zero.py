# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""ZeRO gradient selection and batched L2 norm. No bucket scheduling."""

from __future__ import annotations

from collections.abc import Mapping
import functools
from typing import Any


def selected_gradients(optimizer, gradients, params):
    """Select this rank's contributions before data/model parallel reductions."""
    from deepspeed.runtime.utils import is_model_parallel_parameter

    real_grads = [
        grad for grad in gradients if not getattr(grad, "_zero_padding", False)
    ]
    return [
        grad.detach()
        for grad, param in zip(real_grads, params)
        if grad is not None
        and not getattr(param, "ds_pipe_replicated", False)
        and not getattr(param, "pipe_replicated", False)
        and (optimizer.model_parallel_rank == 0 or is_model_parallel_parameter(param))
    ]


def fast_get_grad_norm_direct_wrapper(original: Any, options: Mapping[str, Any]):
    del options

    @functools.wraps(original)
    def wrapped(self, gradients, params, norm_type=2):
        import torch
        import torch.distributed as dist

        if (
            float(norm_type) != 2.0
            or getattr(self, "has_moe_layers", False)
            or getattr(self, "cpu_offload", False)
        ):
            return original(self, gradients, params, norm_type=norm_type)

        valid_grads = selected_gradients(self, gradients, params)
        if valid_grads:
            norms = torch._foreach_norm(valid_grads, ord=2)
            total_norm = torch.stack(norms).float().square().sum()
        else:
            total_norm = torch.tensor(0.0, dtype=torch.float32, device=self.device)

        dist.all_reduce(total_norm, op=dist.ReduceOp.SUM, group=self.dp_process_group)
        self._model_parallel_all_reduce(tensor=total_norm, op=dist.ReduceOp.SUM)
        total_norm = total_norm**0.5

        total_norm = torch.where(
            torch.isfinite(total_norm),
            total_norm,
            torch.full_like(total_norm, -1.0),
        )
        return total_norm

    return wrapped
