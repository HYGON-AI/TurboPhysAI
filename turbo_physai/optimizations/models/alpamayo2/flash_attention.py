# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Select attention backends before constructing the Alpamayo model."""

from functools import wraps

from . import TRAINING_STAGE


def flash_attention_wrapper(original, options):
    @wraps(original)
    def wrapped(model, config, training_stage="vlm"):
        if training_stage != TRAINING_STAGE:
            raise ValueError(f"ALPAMAYO2_STAGE selects {TRAINING_STAGE}, got {training_stage}")
        # Transformers propagates the parent backend to every nested config.
        config._attn_implementation = "flash_attention_2"
        if training_stage == "expert":
            config.expert_config._attn_implementation = "sdpa"
        return original(model, config, training_stage)

    return wrapped
