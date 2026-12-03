# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause
"""Set the ZeRO-3 parameter persistence threshold to zero."""

from functools import wraps

from accelerate.utils.deepspeed import HfDeepSpeedConfig


def config_init_wrapper(original, options):
    @wraps(original)
    def wrapped(instance, config_file_or_dict):
        config = HfDeepSpeedConfig(config_file_or_dict).config
        config["zero_optimization"]["stage3_param_persistence_threshold"] = 0
        return original(instance, config)

    return wrapped
