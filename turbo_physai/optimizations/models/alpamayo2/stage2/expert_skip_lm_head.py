# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Skip unused VLM logits during frozen-VLM expert training."""

from functools import wraps


def expert_forward_wrapper(original, options):
    @wraps(original)
    def wrapped(model, *args, **kwargs):
        kwargs["expert_skip_vlm_lm_head"] = True
        return original(model, *args, **kwargs)

    return wrapped
