# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Retain the final Stage 1 text layers' activations instead of recomputing them."""

from functools import wraps


def gradient_checkpointing_enable_wrapper(original, options):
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
        return result

    return wrapped
