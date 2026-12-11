# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Apex fused layer/RMS norm backward compatibility for HCU Apex builds.

HCU Apex 1.7.0 ``fused_layer_norm_cuda`` backward extensions omit the trailing
``memory_efficient`` boolean argument expected by Kairos's bundled
``apex_modified.fused_layer_norm`` module. Wrap the lazily imported extension
object with a lightweight proxy that adapts backward calls when needed.
"""

from __future__ import annotations

from collections.abc import Mapping
import functools
import importlib
import inspect
from typing import Any

_BACKWARD_OPS = frozenset(
    {
        "backward_affine",
        "rms_backward_affine",
        "backward",
        "rms_backward",
    }
)
_TARGET_MODULE = "kairos.pipelines.diffsynth._impl.apex_modified.fused_layer_norm"
_HAS_MEMORY_EFFICIENT_BWD: bool | None = None


def _supports_memory_efficient_bwd() -> bool:
    global _HAS_MEMORY_EFFICIENT_BWD
    if _HAS_MEMORY_EFFICIENT_BWD is None:
        try:
            orig = importlib.import_module("apex.normalization.fused_layer_norm")
            params = inspect.signature(
                orig.FusedRMSNormAffineFunction.forward
            ).parameters
            _HAS_MEMORY_EFFICIENT_BWD = "memory_efficient" in params
        except Exception:
            _HAS_MEMORY_EFFICIENT_BWD = True
    return _HAS_MEMORY_EFFICIENT_BWD


class _FusedLayerNormCudaProxy:
    """Proxy omitting the trailing ``memory_efficient`` arg on older Apex builds."""

    def __init__(self, target: Any) -> None:
        self._target = target

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._target, name)
        if name not in _BACKWARD_OPS:
            return attr

        def _compat_backward(*args: Any):
            if _supports_memory_efficient_bwd():
                return attr(*args)
            if not args:
                return attr()
            memory_efficient = bool(args[-1])
            if memory_efficient:
                raise RuntimeError(
                    "memory_efficient=True is not supported by this apex "
                    "fused_layer_norm_cuda build"
                )
            return attr(*args[:-1])

        return _compat_backward


def _ensure_cuda_proxy(module: Any | None = None) -> None:
    if module is None:
        module = importlib.import_module(_TARGET_MODULE)
    ext = getattr(module, "fused_layer_norm_cuda", None)
    if ext is None or isinstance(ext, _FusedLayerNormCudaProxy):
        return
    if _supports_memory_efficient_bwd():
        return
    module.fused_layer_norm_cuda = _FusedLayerNormCudaProxy(ext)


def apex_fused_norm_wrapper(original: Any, options: Mapping[str, Any]):
    del options

    @functools.wraps(original)
    def wrapped(*args: Any, **kwargs: Any):
        _ensure_cuda_proxy()
        result = original(*args, **kwargs)
        _ensure_cuda_proxy()
        return result

    return wrapped
