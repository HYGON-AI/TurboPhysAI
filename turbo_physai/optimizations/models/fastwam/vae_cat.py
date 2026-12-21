# Copyright (c) 2026 The FastWAM Authors
# SPDX-License-Identifier: MIT
# Adapted for TurboPhysAI: package imports, lazy compilation and legacy API compatibility.
# See third_party/licenses/FastWAM-MIT.txt and THIRD_PARTY_NOTICES.md.

"""Temporal concatenation with a fixed channels-last output for frozen VAE."""

import torch
import triton
import triton.language as tl


@triton.jit
def _cat_channels_last(
    A,
    B,
    OUT,
    SIZE: tl.constexpr,
    C: tl.constexpr,
    AT: tl.constexpr,
    BT: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    A0: tl.constexpr,
    A1: tl.constexpr,
    A2: tl.constexpr,
    A3: tl.constexpr,
    A4: tl.constexpr,
    B0: tl.constexpr,
    B1: tl.constexpr,
    B2: tl.constexpr,
    B3: tl.constexpr,
    B4: tl.constexpr,
    PROMOTE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    c = i % C
    w = (i // C) % W
    h = (i // (C * W)) % H
    t = (i // (C * W * H)) % (AT + BT)
    n = i // (C * W * H * (AT + BT))
    ai = n * A0 + c * A1 + t * A2 + h * A3 + w * A4
    bi = n * B0 + c * B1 + (t - AT) * B2 + h * B3 + w * B4
    a = tl.load(A + ai, (i < SIZE) & (t < AT), other=0)
    b = tl.load(B + bi, (i < SIZE) & (t >= AT), other=0)
    if PROMOTE:
        a = a.to(tl.float32)
        b = b.to(tl.float32)
    tl.store(OUT + i, tl.where(t < AT, a, b), i < SIZE)


_KERNEL_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _fits_int32_offsets(x):
    # Strided views can span much more storage than their element count.
    # Reject negative strides and clamp empty dims so Triton int32 offsets stay in [0, 2**31).
    return all(stride >= 0 for stride in x.stride()) and (
        sum(max(size - 1, 0) * stride for size, stride in zip(x.shape, x.stride())) < 2**31
    )


def _can_use_cat_kernel(a, b):
    # The largest supported output at batch 64 has 1,541,406,720 elements.
    # Matching non-temporal dimensions guarantee out.numel() == a.numel() + b.numel().
    # Restrict the Triton path to fp16/bf16/fp32 so mixed-dtype PROMOTE via tl.float32
    # never truncates float64 or wide integer inputs; other dtypes fall back to torch.cat.
    return (
        a.dtype in _KERNEL_DTYPES
        and b.dtype in _KERNEL_DTYPES
        and 1 <= a.shape[0] <= 64
        and a.numel() + b.numel() < 2**31
        and _fits_int32_offsets(a)
        and _fits_int32_offsets(b)
    )


def _allocate_cat_output(a, b):
    # torch.ops callers can bypass temporal_cat. Validate before allocating
    # or using a's geometry to index b, including during fake propagation.
    if a.ndim != 5 or b.ndim != 5:
        raise ValueError("vae_temporal_cat expects two 5D tensors")
    if a.device != b.device:
        raise ValueError("vae_temporal_cat expects inputs on the same device")
    if a.shape[:2] != b.shape[:2] or a.shape[3:] != b.shape[3:]:
        raise ValueError("vae_temporal_cat requires matching N, C, H and W")
    n, c, at, h, w = a.shape
    return torch.empty(
        (n, c, at + b.shape[2], h, w),
        dtype=torch.promote_types(a.dtype, b.dtype),
        device=a.device,
        memory_format=torch.channels_last_3d,
    )


@torch.library.custom_op("turbo_fastwam::vae_temporal_cat", mutates_args=(), device_types="cuda")
def _temporal_cat(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    out = _allocate_cat_output(a, b)
    _, c, at, h, w = a.shape
    bt = b.shape[2]
    if not _can_use_cat_kernel(a, b):
        # Keep the channels-last layout promised by the fake implementation.
        return torch.cat([a, b], dim=2, out=out)
    sa, sb = a.stride(), b.stride()
    if out.numel():
        _cat_channels_last[(triton.cdiv(out.numel(), 512),)](
            a,
            b,
            out,
            out.numel(),
            c,
            at,
            bt,
            h,
            w,
            sa[0],
            sa[1],
            sa[2],
            sa[3],
            sa[4],
            sb[0],
            sb[1],
            sb[2],
            sb[3],
            sb[4],
            a.dtype != b.dtype,
            BLOCK=512,
            num_warps=4,
        )
    return out


_temporal_cat.register_fake(_allocate_cat_output)


def temporal_cat(a, b):
    if (
        a.device.type == "cuda"
        and a.device == b.device
        and a.ndim == b.ndim == 5
        and not (torch.is_grad_enabled() and (a.requires_grad or b.requires_grad))
        and a.shape[:2] == b.shape[:2]
        and a.shape[3:] == b.shape[3:]
        and a.stride(1) == b.stride(1) == 1
        # Restrict dispatch to the two largest cat signatures in the BW trace.
        # Small/untuned shapes retain Inductor's existing producer fusion.
        and a.dtype == b.dtype == torch.bfloat16
        and a.shape[0] >= 1
        and a.shape[2] in (1, 2)
        and b.shape[2] == 4
        and a.shape[1] == 160
        and a.shape[3:] == (112, 224)
    ):
        return _temporal_cat(a, b)
    return torch.cat([a, b], dim=2)
