# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Accumulate only the vocabulary rows touched by the Stage 1 batch in FP32."""

import torch


@torch.library.custom_op("turbo_physai::alpamayo2_embedding_grad", mutates_args=())
def _scatter_grad(ids: torch.Tensor, grad: torch.Tensor, rows: int, pad: int) -> torch.Tensor:
    unique, inv = ids.flatten().unique(return_inverse=True)
    tmp = torch.zeros((unique.numel(), grad.size(-1)), device=grad.device, dtype=torch.float32)
    tmp.index_add_(0, inv, grad.reshape(-1, grad.size(-1)).float())
    result = grad.new_zeros((rows, grad.size(-1)))
    result.index_copy_(0, unique, tmp.to(grad.dtype))
    if pad >= 0:
        result[pad].zero_()
    return result


@_scatter_grad.register_fake
def _scatter_grad_fake(ids, grad, rows, pad):
    return grad.new_empty((rows, grad.size(-1)))


class _Lookup(torch.autograd.Function):
    @staticmethod
    def forward(ctx, ids, weight, pad):
        ctx.save_for_backward(ids)
        ctx.rows, ctx.pad = weight.shape[0], pad
        return torch.nn.functional.embedding(ids, weight, padding_idx=None if pad < 0 else pad)

    @staticmethod
    def backward(ctx, grad):
        ids, = ctx.saved_tensors
        return None, _scatter_grad(ids, grad, ctx.rows, ctx.pad), None


def embedding_region(model, input):
    if model.max_norm is not None or model.sparse or model.scale_grad_by_freq:
        raise ValueError("Stage 1 compact embedding gradients require an unscaled dense embedding")
    return _Lookup.apply(input, model.weight, -1 if model.padding_idx is None else model.padding_idx)
