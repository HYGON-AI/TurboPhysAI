# Copyright 2025 The Qwen Team and The HuggingFace Inc. team. All rights reserved.
# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
# Modified by Hygon.

"""Shared vision and FA2 metadata for VLM training and frozen-prefix expert training."""

from functools import lru_cache, wraps
from threading import local
from typing import NamedTuple

import torch

from . import IS_STAGE1


_region = local()


def _run_region(model, *args, **kwargs):
    # This scope is outside torch.compile. Missing metadata must not select ordinary FA2.
    previous = getattr(_region, "active", False)
    _region.active = True
    try:
        return model._alpamayo_compiled_region(model, *args, **kwargs)
    finally:
        _region.active = previous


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


@lru_cache(maxsize=1)
def _vision_geometry(grids, merge, side, dtype, device):
    """Keep only the last grid's immutable geometry on the consuming device."""
    indices = [[] for _ in range(4)]
    weights = [[] for _ in range(4)]
    orders, coords, lengths = [], [], []
    offset = 0
    if not grids:
        raise ValueError("empty vision grid")
    for t, h, w in grids:
        if min(t, h, w) <= 0 or h % merge or w % merge:
            raise ValueError("vision grid must be positive and divisible by spatial_merge_size")
        hi = torch.linspace(0, side - 1, h, device="cpu")
        wi = torch.linspace(0, side - 1, w, device="cpu")
        hf, wf = hi.int(), wi.int()
        hc, wc = (hf + 1).clip(max=side - 1), (wf + 1).clip(max=side - 1)
        dh, dw = hi - hf, wi - wf
        corners = [(hf * side, wf), (hf * side, wc), (hc * side, wf), (hc * side, wc)]
        coeffs = [(1 - dh, 1 - dw), (1 - dh, dw), (dh, 1 - dw), (dh, dw)]
        for i, ((row, col), (a, b)) in enumerate(zip(corners, coeffs)):
            indices[i].extend((row[:, None] + col[None, :]).flatten().tolist())
            weights[i].extend((a[:, None] * b[None, :]).flatten().tolist())
        order = (torch.arange(h * w, device="cpu") + offset).repeat(t)
        orders.append(order.view(t, h // merge, merge, w // merge, merge)
                      .permute(0, 1, 3, 2, 4).flatten())
        rows = torch.arange(h, device="cpu").view(h // merge, merge)
        cols = torch.arange(w, device="cpu").view(w // merge, merge)
        rr = rows[:, None, :, None].expand(h // merge, w // merge, merge, merge)
        cc = cols[None, :, None, :].expand(h // merge, w // merge, merge, merge)
        coords.append(torch.stack((rr.flatten(), cc.flatten()), -1).repeat(t, 1))
        lengths.extend([h * w] * t)
        offset += h * w
    cu = torch.tensor([0] + lengths, device="cpu", dtype=torch.int32).cumsum(0, dtype=torch.int32).to(device)
    return (torch.tensor(indices, device=device, dtype=torch.long),
            torch.tensor(weights, device=device, dtype=dtype),
            torch.cat(orders).to(device), torch.cat(coords).to(device),
            AttentionMetadata(None, cu, max(lengths), cu.clone()))


def prepare_vision_metadata(model, grid_thw, device, dtype):
    grids = tuple(map(tuple, grid_thw.detach().to(device="cpu", dtype=torch.long).tolist()))
    indices, weights, order, coords, attention = _vision_geometry(
        grids, model.spatial_merge_size, model.num_grid_per_side, dtype, device)
    freq = model.rotary_pos_emb(max(max(h, w) for _, h, w in grids))
    return VisionMetadata(indices, weights, order, freq[coords].flatten(1), attention)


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


def prepare_text_metadata(attention_mask, segment_padding=False, inputs=None):
    """Prepare FA2 boundaries once for the left-padded batch."""
    if attention_mask is None:
        if inputs is None:
            raise ValueError("FA2 requires input_ids or inputs_embeds when attention_mask is absent")
        batch, width = inputs.shape[:2]
        cu = torch.arange(batch + 1, device=inputs.device, dtype=torch.int32) * width
        return AttentionMetadata(None, cu, width, cu.clone())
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
            raise RuntimeError("Alpamayo 2 compile requires FA2 flash_attn.flash_attn_varlen_func")
        # Preserve signature-derived kwargs from the actual installed FA library.
        return (padded, _vendor_flash_varlen, pad, unpad), process_kwargs
    return wrapped


def flash_metadata_condition(*args, **kwargs):
    from .compile_main import disabled

    return not disabled() and ("_alpamayo_fa_metadata" in kwargs or getattr(_region, "active", False))


def flash_metadata_wrapper(original, options):
    """Use original vendor FA; move only padding/scalar preparation out of graphs."""
    @wraps(original)
    def wrapped(q, k, v, attention_mask, query_length, is_causal, *args,
                _alpamayo_fa_metadata=None, **kwargs):
        meta = _alpamayo_fa_metadata
        if meta is None:
            raise RuntimeError("Alpamayo 2 compiled FlashAttention requires per-batch attention metadata")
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


def compiled_module_condition(self, *args, **kwargs):
    return hasattr(self, "_alpamayo_compiled_region")


def parameter_condition(self, *args, **kwargs):
    return hasattr(self, "_alpamayo_compiled_parameter_region")


def vision_forward_wrapper(original, options):
    @wraps(original)
    def wrapped(model, hidden_states, grid_thw, **kwargs):
        metadata = prepare_vision_metadata(model, grid_thw, hidden_states.device,
                                           model._alpamayo_region_dtype)
        return _run_region(model, hidden_states, metadata, **kwargs)
    return wrapped


def bind_stage2_text(module, compiled, options):
    """Select the masked expert or the variable-length VLM adapter once per region."""
    if module.config._attn_implementation != "flash_attention_2":
        return compiled

    segment_padding = options.get("segment_padding", True)

    def vlm_forward(model, *args, attention_mask, **kwargs):
        kwargs["_alpamayo_fa_metadata"] = prepare_text_metadata(attention_mask, segment_padding)
        return compiled(model, *args, attention_mask=None, **kwargs)

    return vlm_forward


def text_forward_wrapper(original, options):
    segment_padding = options.get("segment_padding", True)
    if not isinstance(segment_padding, bool):
        raise ValueError("segment_padding must be a boolean")

    if not IS_STAGE1:
        @wraps(original)
        def expert_training(model, *args, attention_mask, visual_pos_masks=None, **kwargs):
            if visual_pos_masks is not None:
                visual_pos_masks = visual_pos_masks.flatten().nonzero().flatten()
            return model._alpamayo_compiled_region(
                model, *args, attention_mask=attention_mask, visual_pos_masks=visual_pos_masks, **kwargs)
        return expert_training

    @wraps(original)
    def wrapped(model, input_ids=None, attention_mask=None, position_ids=None,
                past_key_values=None, inputs_embeds=None, use_cache=None, cache_position=None,
                visual_pos_masks=None, deepstack_visual_embeds=None, **kwargs):
        # FA2 handles padding through the explicit varlen metadata below.
        inputs = inputs_embeds if inputs_embeds is not None else input_ids
        meta = prepare_text_metadata(attention_mask, segment_padding, inputs)
        if visual_pos_masks is not None:
            visual_pos_masks = visual_pos_masks.flatten().nonzero().flatten()
        return _run_region(
            model, input_ids=input_ids, attention_mask=None, position_ids=position_ids,
            past_key_values=past_key_values, inputs_embeds=inputs_embeds, use_cache=use_cache,
            cache_position=cache_position, visual_pos_masks=visual_pos_masks,
            deepstack_visual_embeds=deepstack_visual_embeds,
            _alpamayo_fa_metadata=meta, **kwargs)
    return wrapped


def parameter_forward_wrapper(original, options):
    """Only the marked embedding and LM head; other Linear/Embedding calls retain original behavior."""
    @wraps(original)
    def wrapped(model, *args, **kwargs):
        region = model._alpamayo_compiled_parameter_region
        return region(model, *args, **kwargs)
    return wrapped
