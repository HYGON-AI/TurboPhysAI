# Copyright 2026 Hygon Information Technology Co., Ltd.
# Hygon-authored contributions are licensed under BSD-3-Clause.
# For the adapted LoopWAM methods, see THIRD_PARTY_NOTICES.md.

"""Compiled normalization regions for the LoopWAM transformer blocks."""

import torch
import torch.nn.functional as F

from .operators import rmsnorm_forward

compile_region = torch.compile(fullgraph=True, dynamic=False, options={"emulate_precision_casts": True})


compiled_rmsnorm = compile_region(rmsnorm_forward)


@compile_region
def norm_mod(x, shift, scale, eps):
    x = F.layer_norm(x, (x.shape[-1],), eps=eps)
    return x * (1 + scale) + shift


def norm_rotate(x, weight, freqs, heads, eps):
    normalized = F.rms_norm(x.float(), (x.shape[-1],), eps=eps).to(x.dtype) * weight
    pairs = normalized.double().reshape(x.shape[0], x.shape[1], heads, -1, 2)
    real, imag = pairs.unbind(-1)
    phase = torch.view_as_real(freqs)
    cos, sin = phase.unbind(-1)
    rotated = torch.stack((real * cos - imag * sin, real * sin + imag * cos), dim=-1)
    return rotated.flatten(2).to(normalized.dtype)


@compile_region
def qk_norm_rope(q, k, wq, wk, freqs, heads, eps_q, eps_k):
    return norm_rotate(q, wq, freqs, heads, eps_q), norm_rotate(k, wk, freqs, heads, eps_k)


def attention_io(self, expert, block, x, freqs, t_mod):
    shift, scale, gate, mlp_shift, mlp_scale, mlp_gate = self._split_modulation(block, t_mod)
    hidden = norm_mod(x, shift, scale, block.norm1.eps)
    attn = block.self_attn
    q, k, v = attn.q(hidden), attn.k(hidden), attn.v(hidden)
    q, k = qk_norm_rope(q, k, attn.norm_q.weight, attn.norm_k.weight, freqs,
                         block.num_heads, attn.norm_q.eps, attn.norm_k.eps)
    return q, k, v, x, gate, mlp_shift, mlp_scale, mlp_gate, bool(getattr(expert, "use_gradient_checkpointing", False))


def post_block(block, residual_x, mixed_attn_out, gate_msa, shift_mlp, scale_mlp, gate_mlp, context_payload):
    x = block.gate(residual_x, gate_msa, block.self_attn.o(mixed_attn_out))
    if context_payload is not None and context_payload.get("context") is not None:
        mask = context_payload.get("mask")
        if mask is not None and mask.dim() == 3:
            mask = mask.unsqueeze(1)
        x = x + block.cross_attn(block.norm3(x), context_payload["context"], ctx_mask=mask)
    hidden = norm_mod(x, shift_mlp, scale_mlp, block.norm2.eps)
    return block.gate(x, gate_mlp, block.ffn(hidden))
