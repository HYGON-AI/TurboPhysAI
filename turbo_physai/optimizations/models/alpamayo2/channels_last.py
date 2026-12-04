# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Use channels-last 3D inputs for Qwen3-VL's visual patch projection."""

import torch
from functools import wraps


def patch_embed_init_wrapper(original, options):
    @wraps(original)
    def wrapped(module, *args, **kwargs):
        result = original(module, *args, **kwargs)
        module.proj._alpamayo_channels_last_3d = True
        return result
    return wrapped


def is_patch_projection(self, input):
    return bool(getattr(self, '_alpamayo_channels_last_3d', False))


def conv3d_forward_wrapper(original, options):
    @wraps(original)
    def wrapped(self, input):
        input = input.contiguous(memory_format=torch.channels_last_3d)
        return original(self, input)
    return wrapped
