# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Select attention backends before constructing the Alpamayo model."""

from functools import wraps


def flash_attention_wrapper(original, options):
    @wraps(original)
    def wrapped(model, config, *args, **kwargs):
        config._attn_implementation = "flash_attention_2"
        if "expert_attn_implementation" in options:
            config.expert_config._attn_implementation = options["expert_attn_implementation"]
        return original(model, config, *args, **kwargs)

    return wrapped
