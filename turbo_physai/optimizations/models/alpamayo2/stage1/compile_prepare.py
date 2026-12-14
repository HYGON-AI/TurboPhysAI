# Copyright 2025 The Qwen Team and The HuggingFace Inc. team. All rights reserved.
# Copyright 2026 Hygon Information Technology Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Modified by Hygon.

"""Complete Qwen3-VL compute regions; batch metadata is prepared outside Dynamo.

No learned value is cached. The original attention projections, FlashAttention
kernel, block checkpoint calls, positional embedding and normalization are used.
"""

from functools import wraps
from typing import NamedTuple

import torch


class AttentionMetadata(NamedTuple):
    indices: torch.Tensor | None
    cu_seqlens: torch.Tensor
    max_length: int
    cu_seqlens_k: torch.Tensor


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


def prepare_text_metadata(attention_mask):
    """Prepare unpadding indices/cu/max once for the fixed training collator."""
    lengths = attention_mask.sum(-1, dtype=torch.int32)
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
            raise RuntimeError("four-region compile requires FA2 flash_attn.flash_attn_varlen_func")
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
            raise RuntimeError("Stage1 compiled FlashAttention requires per-batch attention metadata")
        kwargs.update(position_ids=None, cu_seq_lens_q=meta.cu_seqlens,
            cu_seq_lens_k=meta.cu_seqlens_k, max_length_q=meta.max_length, max_length_k=meta.max_length)
        if meta.indices is None:
            return original(q, k, v, None, query_length, is_causal, *args, **kwargs)
        shape = q.shape
        q = q.flatten(0, 1).index_select(0, meta.indices).unsqueeze(0)
        k = k.flatten(0, 1).index_select(0, meta.indices).unsqueeze(0)
        v = v.flatten(0, 1).index_select(0, meta.indices).unsqueeze(0)
        output = original(q, k, v, None, query_length, is_causal, *args, **kwargs)
        flat = output.reshape(-1, shape[-2], shape[-1])
        return flat.new_zeros((shape[0] * shape[1], shape[-2], shape[-1])).index_copy(
            0, meta.indices, flat).reshape(shape)
    return wrapped


def text_region(model, hidden_states, attention_mask, position_ids, text_position_ids,
                cache_position, visual_indices, deepstack_visual_embeds, fa_metadata, **kwargs):
    """Shared RoPE + every checkpointed Qwen decoder block + final norm."""
    position_embeddings = model.rotary_emb(hidden_states, position_ids)
    for index, layer in enumerate(model.layers):
        hidden_states = layer(hidden_states, attention_mask=attention_mask,
            position_ids=text_position_ids, past_key_values=None, cache_position=cache_position,
            position_embeddings=position_embeddings, _alpamayo_fa_metadata=fa_metadata, **kwargs)
        if deepstack_visual_embeds is not None and index < len(deepstack_visual_embeds):
            features = deepstack_visual_embeds[index].to(hidden_states.device, hidden_states.dtype)
            flat = hidden_states.flatten(0, 1)
            updates = flat.index_select(0, visual_indices) + features
            hidden_states = flat.index_copy(0, visual_indices, updates).reshape(hidden_states.shape)
    return model.norm(hidden_states)


def compiled_module_condition(self, *args, **kwargs):
    return hasattr(self, "_alpamayo_compiled_region")


def parameter_condition(self, *args, **kwargs):
    return hasattr(self, "_alpamayo_compiled_parameter_region")


def vision_forward_wrapper(original, options):
    @wraps(original)
    def wrapped(model, hidden_states, grid_thw, **kwargs):
        region = model._alpamayo_compiled_region
        metadata = prepare_vision_metadata(model, grid_thw, hidden_states.device,
                                           model._alpamayo_region_dtype)
        return region(model, hidden_states, metadata, **kwargs)
    return wrapped


def text_forward_wrapper(original, options):
    @wraps(original)
    def wrapped(model, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None,
                inputs_embeds=None, use_cache=None, cache_position=None, visual_pos_masks=None,
                deepstack_visual_embeds=None, **kwargs):
        region = model._alpamayo_compiled_region
        from transformers.modeling_outputs import BaseModelOutputWithPast
        from transformers.masking_utils import create_causal_mask

        for name in ("output_attentions", "output_hidden_states"):
            if kwargs.pop(name, getattr(model.config, name, False)):
                raise ValueError(f"Stage1 compiled text forward does not support {name}=True")
        return_dict = kwargs.pop("return_dict", None)
        if return_dict is None:
            return_dict = model.config.return_dict
        if past_key_values is not None or (model.config.use_cache if use_cache is None else use_cache):
            raise ValueError("Stage1 compiled training does not support KV cache")
        batch, length = inputs_embeds.shape[:2]
        if cache_position is None:
            cache_position = torch.arange(length, device=inputs_embeds.device)
        if position_ids is None:
            position_ids = cache_position.view(1, 1, -1).expand(3, batch, -1)
        elif position_ids.ndim == 2:
            position_ids = position_ids[None].expand(3, -1, -1)
        if position_ids.shape[0] == 4:
            text_positions, position_ids = position_ids[0], position_ids[1:]
        else:
            text_positions = position_ids[0]
        fa_metadata = prepare_text_metadata(attention_mask)
        mask = create_causal_mask(config=model.config, input_embeds=inputs_embeds,
            attention_mask=attention_mask, cache_position=cache_position, past_key_values=None,
            position_ids=text_positions)
        visual_indices = None
        if deepstack_visual_embeds is not None:
            visual_indices = visual_pos_masks.to(inputs_embeds.device).flatten().nonzero().flatten()
        result = region(model, inputs_embeds, mask, position_ids, text_positions,
            cache_position, visual_indices, deepstack_visual_embeds, fa_metadata, **kwargs)
        output = BaseModelOutputWithPast(last_hidden_state=result, past_key_values=None)
        return output.to_tuple() if return_dict is False else output
    return wrapped


def parameter_forward_wrapper(original, options):
    """Only the marked embedding and LM head; other Linear/Embedding calls retain original behavior."""
    @wraps(original)
    def wrapped(model, *args, **kwargs):
        region = model._alpamayo_compiled_parameter_region
        return region(model, *args, **kwargs)
    return wrapped
