# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Stage 1 text RoPE using AITER's paired Q/K forward and backward kernels."""

import torch


# Keep the AITER extension opaque to Dynamo, with the same output layouts in FakeTensor.
_lib = torch.library.Library("turbo_physai", "FRAGMENT")
_lib.define("alpamayo2_qk_rope(Tensor q, Tensor k, Tensor cos, Tensor sin, bool bwd) -> (Tensor, Tensor)")


def _qk_rope(q, k, cos, sin, bwd):
    from aiter.ops.rope import rope_cached_2c_bwd, rope_cached_2c_fwd

    kernel = rope_cached_2c_bwd if bwd else rope_cached_2c_fwd
    # NeoX split-half rotation, full-width Qwen cos/sin, no unrotated prefix.
    return kernel(q, k, cos, sin, 0, False, False)


def _meta(q, k, cos, sin, bwd):
    return torch.empty_like(q), torch.empty_like(k)


def _setup_context(ctx, inputs, output):
    ctx.save_for_backward(inputs[2], inputs[3])


def _backward(ctx, dq, dk):
    cos, sin = ctx.saved_tensors
    dq, dk = torch.ops.turbo_physai.alpamayo2_qk_rope.default(dq, dk, cos, sin, True)
    return dq, dk, None, None, None


_lib.impl("alpamayo2_qk_rope", _qk_rope, "CUDA")
_lib.impl("alpamayo2_qk_rope", _meta, "Meta")
torch.library.register_autograd(
    "turbo_physai::alpamayo2_qk_rope", _backward, setup_context=_setup_context
)


def supports_rope(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    # AITER consumes one full-width frequency row per token, with no table gradients.
    return (
        unsqueeze_dim == 1 and torch.version.hip is not None and q.is_cuda
        and q.ndim == k.ndim == 4 and q.shape[0] == k.shape[0] and q.shape[2:] == k.shape[2:]
        and q.device == k.device == cos.device == sin.device
        and q.dtype == k.dtype == cos.dtype == sin.dtype
        and q.dtype in (torch.float16, torch.bfloat16)
        and cos.shape == sin.shape == (q.shape[0], q.shape[2], q.shape[3])
        and not cos.requires_grad and not sin.requires_grad
    )


def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    """Flatten batch and sequence together so each sample keeps its own MRoPE table."""
    batch, _, length, dim = q.shape
    tokens = batch * length
    q_out, k_out = torch.ops.turbo_physai.alpamayo2_qk_rope.default(
        q.transpose(1, 2).reshape(tokens, 1, q.shape[1], dim),
        k.transpose(1, 2).reshape(tokens, 1, k.shape[1], dim),
        cos.reshape(tokens, 1, 1, dim).contiguous(),
        sin.reshape(tokens, 1, 1, dim).contiguous(),
        False,
    )
    return (
        q_out.reshape(batch, length, q.shape[1], dim).transpose(1, 2),
        k_out.reshape(batch, length, k.shape[1], dim).transpose(1, 2),
    )
