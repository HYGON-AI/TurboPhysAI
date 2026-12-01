# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause
"""Suppress eager post-step parameter caching in strict native Stage-1 training.

Native ZeRO-3 keeps its own gather/wait lifecycle. This wrapper changes one
configuration field; it does not remove a completion join or mutate DeepSpeed.
"""

import copy
from functools import wraps
import os



def config_init_wrapper(original, options):
    @wraps(original)
    def wrapped(instance, config_file_or_dict):
        if os.environ.get("TURBO_PHYSAI_DISABLE_TORCH_COMPILE") == "1":
            return original(instance, config_file_or_dict)
        if not isinstance(config_file_or_dict, dict):
            from accelerate.utils.deepspeed import HfDeepSpeedConfig

            config_file_or_dict = HfDeepSpeedConfig(config_file_or_dict).config
        config = copy.deepcopy(config_file_or_dict)
        config.setdefault("zero_optimization", {})["stage3_param_persistence_threshold"] = 0
        return original(instance, config)

    return wrapped
