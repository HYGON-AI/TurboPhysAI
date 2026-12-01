# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause
"""Suppress eager post-step parameter caching in strict native Stage-1 training.

Native ZeRO-3 keeps its own gather/wait lifecycle. This wrapper changes one
configuration field; it does not remove a completion join or mutate DeepSpeed.
"""

import copy
from functools import wraps
import os

from turbo_physai.engine.definitions import group, wrap


def config_init_wrapper(original, options):
    @wraps(original)
    def wrapped(instance, config_file_or_dict):
        if os.environ.get("TURBO_PHYSAI_DISABLE_TORCH_COMPILE") == "1":
            return original(instance, config_file_or_dict)
        if not isinstance(config_file_or_dict, dict):
            raise TypeError("remove_redundant_param_gather requires a DeepSpeed configuration dictionary")
        config = copy.deepcopy(config_file_or_dict)
        config.setdefault("zero_optimization", {})["stage3_param_persistence_threshold"] = 0
        return original(instance, config)

    return wrapped


REMOVE_REDUNDANT_PARAM_GATHER = group(
    "alpamayo2.remove_redundant_param_gather",
    wrap(
        target="transformers.integrations.deepspeed.HfDeepSpeedConfig.__init__",
        replacement="turbo_physai.optimizations.models.alpamayo2.remove_redundant_param_gather.config_init_wrapper",
    ),
    depends_on=("alpamayo2.zero3_module_compile",),
)
