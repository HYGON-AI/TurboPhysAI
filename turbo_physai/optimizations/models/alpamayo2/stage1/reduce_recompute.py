# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Control full-layer retention and selective attention checkpointing in Stage 1."""

from functools import partial, wraps


def _attention_context(intermediate_size):
    import torch
    from torch.utils.checkpoint import CheckpointPolicy, create_selective_checkpoint_contexts

    def policy(ctx, op, *args, **kwargs):
        # In a decoder layer only gate, up and down projections use the MLP width.
        if op is torch.ops.aten.mm.default and intermediate_size not in args[1].shape:
            return CheckpointPolicy.MUST_SAVE
        if op.name() == "flash_attn2_c_op::varlen_fwd":
            return CheckpointPolicy.MUST_SAVE
        return CheckpointPolicy.PREFER_RECOMPUTE

    return create_selective_checkpoint_contexts(policy)


def gradient_checkpointing_enable_wrapper(original, options):
    save_attention = options.get("save_attention", False)
    if not isinstance(save_attention, bool):
        raise ValueError("save_attention must be a boolean")
    retain = options.get("retain_last_text_layers", 32)
    if not isinstance(retain, int) or isinstance(retain, bool) or retain <= 0:
        raise ValueError("retain_last_text_layers must be a positive integer")

    @wraps(original)
    def wrapped(model, *args, **kwargs):
        if model.training_stage != "vlm":
            raise ValueError("reduce_recompute requires Stage 1 VLM training")
        layers = model.vlm.model.language_model.layers
        if retain > len(layers):
            raise ValueError("retain_last_text_layers exceeds the number of text layers")
        result = original(model, *args, **kwargs)
        for layer in layers[-retain:]:
            layer.gradient_checkpointing = False
        if save_attention:
            for layer in layers[:-retain]:
                fn = layer._gradient_checkpointing_func
                if fn.keywords.get("use_reentrant", True) or "context_fn" in fn.keywords:
                    raise ValueError("save_attention requires non-reentrant checkpointing without a custom context")
                context = partial(_attention_context, layer.mlp.intermediate_size)
                layer._gradient_checkpointing_func = partial(fn, context_fn=context)
        return result

    return wrapped
