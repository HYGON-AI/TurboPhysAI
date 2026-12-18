# Copyright 2025 The Qwen Team and The HuggingFace Inc. team. All rights reserved.
# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
# Modified by Hygon.

"""Stage 2 vision and text adapters for Qwen with the native per-batch KV cache."""

from functools import wraps
from typing import NamedTuple

import torch


class AttentionMetadata(NamedTuple):
    indices: torch.Tensor | None
    cu_seqlens: torch.Tensor
    max_length: int
    cu_seqlens_k: torch.Tensor
    valid: torch.Tensor | None = None


class VisionMetadata(NamedTuple):
    indices: torch.Tensor
    weights: torch.Tensor
    order: torch.Tensor
    rotary: torch.Tensor
    attention: AttentionMetadata


def prepare_vision_metadata(model, grid_thw, device, dtype):
    """Prepare only non-trainable geometry, with upstream interpolation rounding."""
    grids = grid_thw.detach().to(device="cpu", dtype=torch.long).tolist()
    merge = model.spatial_merge_size
    side = model.num_grid_per_side
    indices = [[] for _ in range(4)]
    weights = [[] for _ in range(4)]
    orders, coords, lengths = [], [], []
    offset = 0
    if not grids:
        raise ValueError("empty vision grid")
    for t, h, w in grids:
        if min(t, h, w) <= 0 or h % merge or w % merge:
            raise ValueError("vision grid must be positive and divisible by spatial_merge_size")
        hi, wi = torch.linspace(0, side - 1, h), torch.linspace(0, side - 1, w)
        hf, wf = hi.int(), wi.int()
        hc, wc = (hf + 1).clip(max=side - 1), (wf + 1).clip(max=side - 1)
        dh, dw = hi - hf, wi - wf
        corners = [(hf * side, wf), (hf * side, wc), (hc * side, wf), (hc * side, wc)]
        coeffs = [(1 - dh, 1 - dw), (1 - dh, dw), (dh, 1 - dw), (dh, dw)]
        for i, ((row, col), (a, b)) in enumerate(zip(corners, coeffs)):
            indices[i].extend((row[:, None] + col[None, :]).flatten().tolist())
            weights[i].extend((a[:, None] * b[None, :]).flatten().tolist())
        order = (torch.arange(h * w) + offset).repeat(t)
        orders.append(order.view(t, h // merge, merge, w // merge, merge)
                      .permute(0, 1, 3, 2, 4).flatten())
        rows = torch.arange(h).view(h // merge, merge)
        cols = torch.arange(w).view(w // merge, merge)
        rr = rows[:, None, :, None].expand(h // merge, w // merge, merge, merge)
        cc = cols[None, :, None, :].expand(h // merge, w // merge, merge, merge)
        coords.append(torch.stack((rr.flatten(), cc.flatten()), -1).repeat(t, 1))
        lengths.extend([h * w] * t)
        offset += h * w
    coords = torch.cat(coords).to(device)
    freq = model.rotary_pos_emb(max(max(h, w) for _, h, w in grids))
    rotary = freq[coords].flatten(1)
    cu = torch.tensor([0] + lengths, device=device, dtype=torch.int32).cumsum(0, dtype=torch.int32)
    return VisionMetadata(
        torch.tensor(indices, dtype=torch.long, device=device),
        torch.tensor(weights, dtype=dtype, device=device),
        torch.cat(orders).to(device), rotary,
        AttentionMetadata(None, cu, max(lengths), cu.clone()))


def vision_region(model, hidden_states, metadata, **kwargs):
    """Patch embedding + every Encoder block + all DeepStack/patch mergers."""
    hidden_states = model.patch_embed(hidden_states)
    positions = model.pos_embed(metadata.indices) * metadata.weights[:, :, None]
    positions = positions[0] + positions[1] + positions[2] + positions[3]
    hidden_states = hidden_states + positions.index_select(0, metadata.order)
    seq_len = hidden_states.shape[0]
    hidden_states = hidden_states.reshape(seq_len, -1)
    rotary = metadata.rotary.reshape(seq_len, -1)
    emb = torch.cat((rotary, rotary), -1)
    position_embeddings = (emb.cos(), emb.sin())
    deepstack = []
    for index, block in enumerate(model.blocks):
        hidden_states = block(hidden_states, cu_seqlens=metadata.attention.cu_seqlens,
            position_embeddings=position_embeddings,
            _alpamayo_fa_metadata=metadata.attention, **kwargs)
        if index in model.deepstack_visual_indexes:
            merger = model.deepstack_merger_list[model.deepstack_visual_indexes.index(index)]
            deepstack.append(merger(hidden_states))
    return model.merger(hidden_states), deepstack


def prepare_text_metadata(attention_mask, segment_padding):
    """Prepare unpadding indices/cu/max once for the fixed training collator."""
    lengths = attention_mask.sum(-1, dtype=torch.int32)
    if segment_padding:
        # Each row contributes a separate padding prefix and a causal text suffix.
        batch, width = attention_mask.shape
        ends = torch.arange(1, batch + 1, device=lengths.device, dtype=torch.int32) * width
        boundaries = torch.stack((ends - lengths, ends), dim=1).flatten()
        cu = torch.nn.functional.pad(boundaries, (1, 0)).unique_consecutive()
        return AttentionMetadata(None, cu, width, cu.clone(), attention_mask.bool())

    max_length = int(lengths.max().item())
    indices = attention_mask.flatten().nonzero(as_tuple=False).flatten()
    cu = torch.nn.functional.pad(lengths.cumsum(0, dtype=torch.int32), (1, 0))
    # Dynamo's autograd.Function HOP requires distinct tensor input identities.
    return AttentionMetadata(indices, cu, max_length, cu.clone())


@torch.compiler.allow_in_graph
def _vendor_flash_varlen(*args, **kwargs):
    # Keep the legacy autograd.Function out of Dynamo's nested checkpoint tracer.
    # AOTAutograd still traces its original forward/backward into vendor custom
    # ops. Every tensor is an explicit argument; no parameters or state are closed over.
    from flash_attn import flash_attn_varlen_func
    return flash_attn_varlen_func(*args, **kwargs)


def flash_import_condition(implementation=None, *args, **kwargs):
    from .compile_main import disabled

    return not disabled() and implementation in (None, "flash_attention_2")


def flash_import_wrapper(original, options):
    @wraps(original)
    def wrapped(implementation=None, *args, **kwargs):
        result = original(implementation, *args, **kwargs)
        from flash_attn import flash_attn_varlen_func
        (padded, varlen, pad, unpad), process_kwargs = result
        if varlen is not flash_attn_varlen_func:
            raise RuntimeError("Stage2 six-region compile requires FA2 flash_attn.flash_attn_varlen_func")
        # Preserve signature-derived kwargs from the actual installed FA library.
        return (padded, _vendor_flash_varlen, pad, unpad), process_kwargs
    return wrapped


def flash_metadata_condition(*args, **kwargs):
    from .compile_main import disabled

    return not disabled() and "_alpamayo_fa_metadata" in kwargs


def flash_metadata_wrapper(original, options):
    """Use original vendor FA; move only padding/scalar preparation out of graphs."""
    @wraps(original)
    def wrapped(q, k, v, attention_mask, query_length, is_causal, *args,
                _alpamayo_fa_metadata=None, **kwargs):
        meta = _alpamayo_fa_metadata
        if meta is None:
            raise RuntimeError("Stage2 compiled FlashAttention requires per-batch attention metadata")
        kwargs.update(position_ids=None, cu_seq_lens_q=meta.cu_seqlens,
            cu_seq_lens_k=meta.cu_seqlens_k, max_length_q=meta.max_length, max_length_k=meta.max_length)
        if meta.indices is None:
            output = original(q, k, v, None, query_length, is_causal, *args, **kwargs)
            if meta.valid is not None:
                output = output.masked_fill(~meta.valid[..., None, None], 0)
            return output
        shape = q.shape
        q = q.flatten(0, 1).index_select(0, meta.indices).unsqueeze(0)
        k = k.flatten(0, 1).index_select(0, meta.indices).unsqueeze(0)
        v = v.flatten(0, 1).index_select(0, meta.indices).unsqueeze(0)
        output = original(q, k, v, None, query_length, is_causal, *args, **kwargs)
        flat = output.reshape(-1, shape[-2], shape[-1])
        return flat.new_zeros((shape[0] * shape[1], shape[-2], shape[-1])).index_copy(
            0, meta.indices, flat).reshape(shape)
    return wrapped


def deepstack_wrapper(original, options):
    """The text wrapper supplies flat row numbers instead of a boolean mask."""
    @wraps(original)
    def wrapped(model, hidden_states, visual_pos_masks, visual_embeds):
        flat = hidden_states.flatten(0, 1)
        updates = flat.index_select(0, visual_pos_masks) + visual_embeds.to(hidden_states)
        return flat.index_copy(0, visual_pos_masks, updates).reshape_as(hidden_states)
    return wrapped


def parameter_condition(self, input):
    return hasattr(self, "_turbo_stage2_parameter_region")


def parameter_forward_wrapper(original, options):
    @wraps(original)
    def wrapped(model, input):
        return model._turbo_stage2_parameter_region(model, input)
    return wrapped


def vision_condition(self, hidden_states, grid_thw, **kwargs):
    return hasattr(self, "_turbo_stage2_vision_region")


def text_condition(self, *args, **kwargs):
    return hasattr(self, "_turbo_stage2_text_region")


def vision_forward_wrapper(original, options):
    @wraps(original)
    def wrapped(model, hidden_states, grid_thw, **kwargs):
        metadata = prepare_vision_metadata(model, grid_thw, hidden_states.device,
                                           model._turbo_stage2_region_dtype)
        return model._turbo_stage2_vision_region(model, hidden_states, metadata, **kwargs)
    return wrapped


def text_forward_wrapper(original, options):
    segment_padding = options.get("segment_padding", False)
    if not isinstance(segment_padding, bool):
        raise ValueError("segment_padding must be a boolean")

    @wraps(original)
    def wrapped(model, *args, attention_mask, visual_pos_masks=None, **kwargs):
        # The frozen VLM uses FA2. The SDPA expert consumes its cropped KV cache
        # and must keep the original mask over the prefix and action tokens.
        if model.config._attn_implementation == "flash_attention_2":
            kwargs["_alpamayo_fa_metadata"] = prepare_text_metadata(attention_mask, segment_padding)
            attention_mask = None
        if visual_pos_masks is not None:
            visual_pos_masks = visual_pos_masks.flatten().nonzero().flatten()
        return model._turbo_stage2_text_region(
            model, *args, attention_mask=attention_mask, visual_pos_masks=visual_pos_masks, **kwargs)
    return wrapped
