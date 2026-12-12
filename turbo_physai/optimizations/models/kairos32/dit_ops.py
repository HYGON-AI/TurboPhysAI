# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""FP32 real-arithmetic RoPE and redundant modulation transfer elimination."""

from __future__ import annotations

from collections.abc import Mapping
import functools
from typing import Any


def rope_apply_real(x, freqs, num_heads):
    import torch

    bsz, seq_len, dim = x.shape
    xr = x.view(bsz, seq_len, num_heads, -1, 2).float()
    x0, x1 = xr.unbind(-1)
    if freqs.is_complex():
        cos, sin = freqs.real.float(), freqs.imag.float()
    else:
        cos, sin = freqs.float().unbind(-1)
    y0 = x0 * cos - x1 * sin
    y1 = x0 * sin + x1 * cos
    return torch.stack((y0, y1), dim=-1).reshape(bsz, seq_len, dim).to(x.dtype)


def rope_apply_for3d_real(x, num_frames, freqs, num_heads):
    del num_frames
    return rope_apply_real(x, freqs, num_heads)


def real_dit_block_forward_get_qkv_wrapper(original: Any, options: Mapping[str, Any]):
    del options
    mod_globals = original.__globals__

    @functools.wraps(original)
    def wrapped(
        dit_block,
        tokens,
        freqs,
        t_mod,
    ):
        import torch

        has_seq = len(t_mod.shape) == 4
        chunk_dim = 2 if has_seq else 1
        len_t_mod_shape = len(t_mod.shape)

        block = dit_block
        x = tokens
        modulation = block.modulation
        if modulation.dtype != t_mod.dtype or modulation.device != t_mod.device:
            modulation = modulation.to(dtype=t_mod.dtype, device=t_mod.device)
        scale_msa, shift_msa, gate_msa, scale_mlp, shift_mlp, gate_mlp = (
            modulation + t_mod
        ).chunk(6, dim=chunk_dim)
        if has_seq:
            scale_msa, shift_msa, gate_msa, scale_mlp, shift_mlp, gate_mlp = (
                scale_msa.squeeze(2),
                shift_msa.squeeze(2),
                gate_msa.squeeze(2),
                scale_mlp.squeeze(2),
                shift_mlp.squeeze(2),
                gate_mlp.squeeze(2),
            )

        use_seq_parallel = block.use_seq_parallel
        if (not block.is_first_block) and use_seq_parallel:
            gather_fn = mod_globals["gather_forward_split_backward_sp"]
            full_x = gather_fn(x, block.context_group)
        else:
            full_x = x

        modulate_fn = mod_globals["modulate"]
        input_x = modulate_fn(block.self_attn_norm(full_x), shift_msa, scale_msa)

        if block.use_linear_attn:
            if input_x.shape[1] > block.gated_delta_chunk_size:
                fla_cache_cls = mod_globals["fla_Cahce"]
                cache = fla_cache_cls.from_legacy_cache()
                outputs = []
                for start in range(0, input_x.shape[1], block.gated_delta_chunk_size):
                    x_chunk = input_x[
                        :, start : start + block.gated_delta_chunk_size, :
                    ]
                    out_chunk, _, cache = block.gated_delta(
                        x_chunk,
                        past_key_values=cache,
                        use_cache=True,
                    )
                    outputs.append(out_chunk)
                attn_out = torch.cat(outputs, dim=1)
            else:
                attn_out, _, _ = block.gated_delta(input_x)

            q = None
            k = None
            v = None
            gated_delta_out = attn_out
        else:
            q, k, v = block.self_attn.get_atten_qkv(
                input_x, f=None, freqs=freqs, L=None
            )
            gated_delta_out = None
        return (
            q,
            k,
            v,
            full_x,
            gate_msa,
            shift_mlp,
            scale_mlp,
            gate_mlp,
            gated_delta_out,
            len_t_mod_shape,
        )

    return wrapped


def flex_dispatch_wrapper(original, options):
    import torch
    from torch.nn.attention.flex_attention import flex_attention

    @functools.wraps(original)
    def wrapped(*args, **kwargs):
        if torch.compiler.is_compiling():
            return flex_attention(*args, **kwargs)
        return original(*args, **kwargs)

    return wrapped


def native_rms_norm_wrapper(original, options):
    import torch.nn.functional as F

    @functools.wraps(original)
    def wrapped(self, input):
        if input.is_cuda and self.tp_group is None:
            weight = self.weight
            if weight is not None and weight.dtype != input.dtype:
                weight = weight.to(dtype=input.dtype)
            return F.rms_norm(input, self.normalized_shape, weight, self.eps)
        return original(self, input)

    return wrapped
