# Copyright 2025 The Qwen Team and The HuggingFace Inc. team. All rights reserved.
# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
# Modified by Hygon. Adapted from HuggingFace Transformers v4.57.1,
# src/transformers/models/qwen3_vl/modeling_qwen3_vl.py, commit
# a47e6666f8f9a61e44a5d149c5e3d230e6c8053c.
"""Skip only the unconsumed prefix of the final text block's MLP.

The outer loss-only helper supplies positive ``logits_to_keep``. Native HF
``labels`` calls and full-output consumers keep their original behavior.
Per-call suffix metadata crosses the existing text region and checkpoint
kwargs; it is never stored in a module or ambient context.
"""

from functools import wraps

import torch

from turbo_physai.engine.definitions import group, wrap


SUFFIX_IDS_KWARG = "_turbo_last_mlp_suffix_ids"


def conditional_forward_wrapper(original, options):
    @wraps(original)
    def wrapped(model, *args, **kwargs):
        # This key is private to the pair of wrappers, never caller authority.
        kwargs.pop(SUFFIX_IDS_KWARG, None)
        # Match the fixed upstream positional argument contract without changing
        # how fallback calls bind their arguments or inserting extra defaults.
        ids = kwargs.get("input_ids", args[0] if args else None)
        keep = kwargs.get("logits_to_keep", args[11] if len(args) > 11 else 0)
        labels = kwargs.get("labels", args[5] if len(args) > 5 else None)
        past = kwargs.get("past_key_values", args[3] if len(args) > 3 else None)
        text = model.model.language_model
        supported = (
            model.training and type(keep) is int and labels is None
            and kwargs.get("use_cache") is False and past is None
            and isinstance(ids, torch.Tensor) and ids.ndim == 2
            and ids.shape[0] > 0 and 2 <= keep < ids.shape[1]
            and callable(getattr(text, "_alpamayo_compiled_region", None))
            and not kwargs.get("output_hidden_states", False)
            and not kwargs.get("output_attentions", False)
            and kwargs.get("return_dict", True) is not False
            and not getattr(model.config, "output_hidden_states", False)
            and not getattr(model.config, "output_attentions", False)
            and not getattr(text.config, "output_hidden_states", False)
            and not getattr(text.config, "output_attentions", False)
        )
        if supported:
            suffix_ids = ids[:, -keep:]
            # Tensor shape, not a Python integer guard, carries K into the Qwen
            # fullgraph. These bounds cover the deliberately supported branch.
            torch._dynamo.mark_dynamic(suffix_ids, 1, min=2, max=ids.shape[1] - 1)
            kwargs[SUFFIX_IDS_KWARG] = suffix_ids
        return original(model, *args, **kwargs)
    return wrapped


def decoder_forward_wrapper(original, options):
    @wraps(original)
    def wrapped(layer, hidden_states, *args, **kwargs):
        suffix_ids = kwargs.pop(SUFFIX_IDS_KWARG, None)
        attention = layer.self_attn
        if (suffix_ids is None or not layer.training
                or attention.layer_idx != attention.config.num_hidden_layers - 1
                or "past_key_value" in kwargs):
            return original(layer, hidden_states, *args, **kwargs)

        names = ("position_embeddings", "attention_mask", "position_ids",
                 "past_key_values", "use_cache", "cache_position")
        if len(args) > len(names) or any(name in kwargs for name in names[:len(args)]):
            return original(layer, hidden_states, *args, **kwargs)
        arguments = dict(zip(names, args))
        arguments.update(kwargs)
        position_embeddings = arguments.pop("position_embeddings", None)
        attention_mask = arguments.pop("attention_mask", None)
        position_ids = arguments.pop("position_ids", None)
        past_key_values = arguments.pop("past_key_values", None)
        use_cache = arguments.pop("use_cache", False)
        cache_position = arguments.pop("cache_position", None)
        if past_key_values is not None or use_cache or position_embeddings is None:
            return original(layer, hidden_states, *args, **kwargs)
        if not isinstance(suffix_ids, torch.Tensor) or suffix_ids.ndim != 2:
            raise ValueError("last text MLP requires two-dimensional suffix Tensor metadata")
        keep = suffix_ids.shape[1]
        if suffix_ids.shape[0] != hidden_states.shape[0] or not 2 <= keep < hidden_states.shape[1]:
            raise ValueError("last text MLP suffix metadata does not match hidden-state geometry")

        # Preserve upstream attention, both residuals and normalization. The
        # only arithmetic removal is the final MLP's unconsumed prefix rows.
        residual = hidden_states
        hidden_states = layer.input_layernorm(hidden_states)
        hidden_states, _ = attention(
            hidden_states=hidden_states, attention_mask=attention_mask,
            position_ids=position_ids, past_key_values=past_key_values,
            use_cache=use_cache, cache_position=cache_position,
            position_embeddings=position_embeddings, **arguments,
        )
        hidden_states = residual + hidden_states
        residual = hidden_states
        normalized = layer.post_attention_layernorm(hidden_states)
        suffix = layer.mlp(normalized[:, -keep:, :])
        prefix = suffix.new_zeros((hidden_states.shape[0], hidden_states.shape[1] - keep,
                                   hidden_states.shape[2]))
        return residual + torch.cat((prefix, suffix), dim=1)
    return wrapped


LAST_TEXT_MLP_SUFFIX = group(
    "alpamayo2.last_text_mlp_suffix",
    wrap(
        target="transformers.models.qwen3_vl.modeling_qwen3_vl.Qwen3VLForConditionalGeneration.forward",
        replacement="turbo_physai.optimizations.models.alpamayo2.last_text_mlp_suffix.conditional_forward_wrapper",
    ),
    wrap(
        target="transformers.models.qwen3_vl.modeling_qwen3_vl.Qwen3VLTextDecoderLayer.forward",
        replacement="turbo_physai.optimizations.models.alpamayo2.last_text_mlp_suffix.decoder_forward_wrapper",
    ),
    depends_on=("alpamayo2.loss_only_lm_head", "alpamayo2.zero3_module_compile"),
)
