# Copyright (c) 2026 The FastWAM Authors
# SPDX-License-Identifier: MIT
# Adapted for TurboPhysAI: package imports, lazy compilation and legacy API compatibility.
# See third_party/licenses/FastWAM-MIT.txt and THIRD_PARTY_NOTICES.md.

"""FP32 safe Softmax kernels for the two large BW training signatures."""

from typing import Optional

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

_CONFIG = {326: (4, 1), 129: (4, 1)}
_BWD_CONFIG = {326: (8, 8)}


@triton.jit
def _forward(
    X,
    MASK,
    Y,
    ROWS: tl.constexpr,
    HEADS: tl.constexpr,
    Q: tl.constexpr,
    K: tl.constexpr,
    PITCH: tl.constexpr,
    X0: tl.constexpr,
    X1: tl.constexpr,
    X2: tl.constexpr,
    X3: tl.constexpr,
    M0: tl.constexpr,
    M1: tl.constexpr,
    M2: tl.constexpr,
    M3: tl.constexpr,
    HAS_MASK: tl.constexpr,
    BOOL_MASK: tl.constexpr,
    R: tl.constexpr,
    C: tl.constexpr,
):
    rows = tl.program_id(0) * R + tl.arange(0, R)
    cols = tl.arange(0, C)
    b = rows // (HEADS * Q)
    h = (rows // Q) % HEADS
    q = rows % Q
    valid = (rows[:, None] < ROWS) & (cols[None, :] < K)
    offsets = b[:, None] * X0 + h[:, None] * X1 + q[:, None] * X2 + cols[None, :] * X3
    x = tl.load(X + offsets, valid, other=-float("inf"))
    if HAS_MASK:
        mo = b[:, None] * M0 + h[:, None] * M1 + q[:, None] * M2 + cols[None, :] * M3
        m = tl.load(MASK + mo, valid, other=0)
        if BOOL_MASK:
            x = x + tl.where(m, 0.0, -float("inf"))
        else:
            x = x + m.to(tl.float32)
    maximum = tl.max(x, 1)
    empty = maximum == -float("inf")
    maximum = tl.where(empty, 0.0, maximum)
    e = tl.exp(x - maximum[:, None])
    total = tl.sum(e, 1)
    total = tl.where(empty, 1.0, total)
    y = e / total[:, None]
    tl.store(Y + (rows // Q)[:, None] * PITCH + q[:, None] * K + cols[None, :], y, valid)


@triton.jit
def _backward(
    DY,
    P,
    DX,
    ROWS: tl.constexpr,
    HEADS: tl.constexpr,
    Q: tl.constexpr,
    K: tl.constexpr,
    PITCH: tl.constexpr,
    D0: tl.constexpr,
    D1: tl.constexpr,
    D2: tl.constexpr,
    D3: tl.constexpr,
    P0: tl.constexpr,
    P1: tl.constexpr,
    P2: tl.constexpr,
    P3: tl.constexpr,
    R: tl.constexpr,
    C: tl.constexpr,
):
    rows = tl.program_id(0) * R + tl.arange(0, R)
    cols = tl.arange(0, C)
    b = rows // (HEADS * Q)
    h = (rows // Q) % HEADS
    q = rows % Q
    valid = (rows[:, None] < ROWS) & (cols[None, :] < K)
    dy = tl.load(
        DY + b[:, None] * D0 + h[:, None] * D1 + q[:, None] * D2 + cols[None, :] * D3, valid, other=0
    )
    p = tl.load(P + b[:, None] * P0 + h[:, None] * P1 + q[:, None] * P2 + cols[None, :] * P3, valid, other=0)
    product = p * dy
    dot = tl.sum(product, 1)
    dx = tl.fma(-p, dot[:, None], product)
    tl.store(DX + (rows // Q)[:, None] * PITCH + q[:, None] * K + cols[None, :], dx, valid)


def _mask_strides(mask):
    shape = (1,) * (4 - mask.ndim) + tuple(mask.shape)
    strides = (0,) * (4 - mask.ndim) + tuple(mask.stride())
    return tuple(0 if s == 1 else stride for s, stride in zip(shape, strides))


def _empty_aligned(x):
    b, h, q, k = x.shape
    pitch = ((q * k + 31) // 32) * 32
    return torch.empty_strided((b, h, q, k), (h * pitch, pitch, k, 1), device=x.device, dtype=torch.float32)


@torch.library.custom_op("turbo_fastwam::safe_softmax_fp32_aligned", mutates_args=(), device_types="cuda")
def safe_softmax(scores: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
    if scores.ndim != 4 or scores.shape[-1] not in _CONFIG:
        raise ValueError(f"safe_softmax expects 4D scores with K in {sorted(_CONFIG)}, got shape {tuple(scores.shape)}")
    b, h, q, k = scores.shape
    out = _empty_aligned(scores)
    ss = scores.stride()
    ms = (0, 0, 0, 0) if mask is None else _mask_strides(mask)
    r, w = _CONFIG[k]
    _forward[(triton.cdiv(b * h * q, r),)](
        scores,
        scores if mask is None else mask,
        out,
        b * h * q,
        h,
        q,
        k,
        out.stride(1),
        ss[0],
        ss[1],
        ss[2],
        ss[3],
        ms[0],
        ms[1],
        ms[2],
        ms[3],
        mask is not None,
        mask is not None and mask.dtype == torch.bool,
        R=r,
        C=triton.next_power_of_2(k),
        num_warps=w,
    )
    return out


@safe_softmax.register_fake
def _forward_fake(scores, mask):
    if scores.ndim != 4 or scores.shape[-1] not in _CONFIG:
        raise ValueError(f"safe_softmax expects 4D scores with K in {sorted(_CONFIG)}, got shape {tuple(scores.shape)}")
    return _empty_aligned(scores)


@torch.library.custom_op("turbo_fastwam::softmax_backward_fp32_aligned", mutates_args=(), device_types="cuda")
def softmax_backward(grad: torch.Tensor, probability: torch.Tensor) -> torch.Tensor:
    if (
        probability.ndim != 4
        or grad.shape != probability.shape
        or probability.shape[-1] not in _BWD_CONFIG
    ):
        raise ValueError(
            f"softmax_backward expects matching 4D tensors with K in {sorted(_BWD_CONFIG)}, "
            f"got grad={tuple(grad.shape)} and probability={tuple(probability.shape)}"
        )
    b, h, q, k = probability.shape
    out = _empty_aligned(probability)
    ds, ps = grad.stride(), probability.stride()
    r, w = _BWD_CONFIG[k]
    _backward[(triton.cdiv(b * h * q, r),)](
        grad,
        probability,
        out,
        b * h * q,
        h,
        q,
        k,
        out.stride(1),
        ds[0],
        ds[1],
        ds[2],
        ds[3],
        ps[0],
        ps[1],
        ps[2],
        ps[3],
        R=r,
        C=triton.next_power_of_2(k),
        num_warps=w,
    )
    return out


@softmax_backward.register_fake
def _backward_fake(grad, probability):
    if (
        probability.ndim != 4
        or grad.shape != probability.shape
        or probability.shape[-1] not in _BWD_CONFIG
    ):
        raise ValueError(
            f"softmax_backward expects matching 4D tensors with K in {sorted(_BWD_CONFIG)}, "
            f"got grad={tuple(grad.shape)} and probability={tuple(probability.shape)}"
        )
    return _empty_aligned(probability)


def _setup_context(ctx, inputs, output):
    ctx.save_for_backward(output)


def _autograd_backward(ctx, grad):
    probability = ctx.saved_tensors[0]
    # At 129 columns the existing compiled backward is faster than the custom
    # kernel; retain it rather than regress a hot path.
    if probability.shape[-1] == 129:
        return torch.ops.aten._softmax_backward_data.default(grad, probability, -1, torch.float32), None
    return softmax_backward(grad, probability), None


safe_softmax.register_autograd(_autograd_backward, setup_context=_setup_context)


def attention_with_softmax(q, k, v, mask=None):
    eligible = (
        q.device.type == "cuda"
        and q.dtype == k.dtype == v.dtype == torch.bfloat16
        and q.shape[:2] == k.shape[:2] == v.shape[:2] in ((12, 24), (16, 24))
        and q.shape[-1] == k.shape[-1] == v.shape[-1] == 128
        and (q.shape[2], k.shape[2]) in ((326, 326), (294, 129))
        and v.shape[2] == k.shape[2]
        and (not torch.is_autocast_enabled("cuda") or torch.get_autocast_dtype("cuda") == torch.bfloat16)
        and mask is not None
        and 2 <= mask.ndim <= 4
        and not mask.requires_grad
        and mask.device == q.device
        and mask.dtype in (torch.bool, torch.bfloat16, torch.float32)
    )
    if not eligible:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    shape = (1,) * (4 - mask.ndim) + tuple(mask.shape)
    for actual, expected in zip(shape, (q.shape[0], q.shape[1], q.shape[2], k.shape[2])):
        if actual not in (1, expected):
            raise ValueError("Attention mask is not broadcastable to [B,H,Q,K]")
    with torch.autocast("cuda", enabled=False):
        # Match SDPA MATH: FP32 casts, scale Q and K separately, FP32 PV.
        scale = q.shape[-1] ** -0.25
        b, h, ql, d = q.shape
        kl = k.shape[2]
        qs = (q.float() * scale).reshape(b * h, ql, d)
        kt = (k.float().transpose(-2, -1) * scale).reshape(b * h, d, kl)
        scores = torch.bmm(qs, kt).reshape(b, h, ql, kl)
        probabilities = safe_softmax(scores, mask)
        out = torch.bmm(probabilities.reshape(b * h, ql, kl), v.float().reshape(b * h, kl, d))
        return out.reshape(b, h, ql, d).to(q.dtype)
