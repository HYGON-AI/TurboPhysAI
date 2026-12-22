# Copyright (c) 2026 The FastWAM Authors
# SPDX-License-Identifier: MIT
# Adapted for TurboPhysAI: package imports, lazy compilation and legacy API compatibility.
# See third_party/licenses/FastWAM-MIT.txt and THIRD_PARTY_NOTICES.md.

import functools
import threading

from fastwam.models.wan22.helpers import loader as _upstream_loader
from fastwam.models.wan22.helpers.loader import (
    SKIPPED_PRETRAIN_SENTINEL,
    Wan22LoadedComponents,
    _resolve_configs,
)

from .wan_video_dit import WanVideoDiT

_LOADER_LOCK = threading.RLock()
_UPSTREAM_VALIDATE_DIT = _upstream_loader._validate_dit_config
_UPSTREAM_LOAD_REGISTERED = _upstream_loader._load_registered_model
_UPSTREAM_LOAD_COMPONENTS = _upstream_loader.load_wan22_ti2v_5b_components

WAN22_MODEL_REGISTRY = [
    {**entry, "model_class": WanVideoDiT} if entry.get("model_name") == "wan_video_dit" else dict(entry)
    for entry in _upstream_loader.WAN22_MODEL_REGISTRY
]


def _validate_dit_config(dit_config):
    with _LOADER_LOCK:
        orig_dit = _upstream_loader.WanVideoDiT
        _upstream_loader.WanVideoDiT = WanVideoDiT
        try:
            return _UPSTREAM_VALIDATE_DIT(dit_config)
        finally:
            _upstream_loader.WanVideoDiT = orig_dit


def _load_registered_model(*args, **kwargs):
    with _LOADER_LOCK:
        orig_registry = _upstream_loader.WAN22_MODEL_REGISTRY
        _upstream_loader.WAN22_MODEL_REGISTRY = WAN22_MODEL_REGISTRY
        try:
            return _UPSTREAM_LOAD_REGISTERED(*args, **kwargs)
        finally:
            _upstream_loader.WAN22_MODEL_REGISTRY = orig_registry


@functools.wraps(_UPSTREAM_LOAD_COMPONENTS)
def load_wan22_ti2v_5b_components(*args, **kwargs):
    with _LOADER_LOCK:
        orig_dit = _upstream_loader.WanVideoDiT
        orig_registry = _upstream_loader.WAN22_MODEL_REGISTRY
        _upstream_loader.WanVideoDiT = WanVideoDiT
        _upstream_loader.WAN22_MODEL_REGISTRY = WAN22_MODEL_REGISTRY
        try:
            return _UPSTREAM_LOAD_COMPONENTS(*args, **kwargs)
        finally:
            _upstream_loader.WanVideoDiT = orig_dit
            _upstream_loader.WAN22_MODEL_REGISTRY = orig_registry
