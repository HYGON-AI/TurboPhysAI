# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Shared optimizer defaults and dense gradient packing."""

from __future__ import annotations

from collections.abc import Mapping
import functools
from typing import Any


def _is_gpu_float_param(param: Any) -> bool:
    """Accept tensors and the named-parameter pairs supported by PyTorch."""
    import torch

    if isinstance(param, tuple) and len(param) == 2 and isinstance(param[0], str):
        param = param[1]
    return (
        isinstance(param, torch.Tensor)
        and param.device.type == "cuda"
        and torch.is_floating_point(param)
    )


def _prepare_params(params: Any) -> tuple[Any, bool]:
    """Materialize iterators once so both eligibility checks and AdamW see them."""
    import torch

    if isinstance(params, torch.Tensor):
        return params, False
    try:
        params_iterator = iter(params)
    except TypeError:
        return params, False
    params = list(params_iterator)

    if not params:
        return params, False

    if not isinstance(params[0], dict):
        return params, all(_is_gpu_float_param(param) for param in params)

    if any(
        not isinstance(group, dict)
        or "params" not in group
        or "fused" in group
        or "foreach" in group
        or group.get("differentiable", False)
        for group in params
    ):
        return params, False

    eligible = True
    has_params = False
    for group in params:
        group_params = group["params"]
        if isinstance(group_params, torch.Tensor):
            group_params = [group_params]
        elif isinstance(group_params, set):
            eligible = False
            continue
        else:
            try:
                group_iterator = iter(group_params)
            except TypeError:
                eligible = False
                continue
            group_params = list(group_iterator)
            group["params"] = group_params
        has_params = has_params or bool(group_params)
        eligible = eligible and all(
            _is_gpu_float_param(param) for param in group_params
        )
    return params, eligible and has_params


def convert_adamw_to_fused(optimizer: Any) -> Any:
    """Rebuild an uninitialized native ``torch.optim.AdamW`` with ``fused=True``."""
    import torch

    adamw_cls = getattr(torch.optim.AdamW, "__wrapped__", torch.optim.AdamW)
    if type(optimizer) is not adamw_cls:
        raise TypeError("fused_adamw requires native torch.optim.AdamW")
    if optimizer.state:
        raise ValueError(
            "fused_adamw must be configured before optimizer state is initialized"
        )
    for group in optimizer.param_groups:
        if group.get("differentiable"):
            raise ValueError("fused_adamw does not support differentiable AdamW")
    defaults = {**optimizer.defaults, "fused": True, "foreach": False}
    # PyTorch 2.x injects decoupled_weight_decay into Adam's defaults dict,
    # but AdamW.__init__ does not accept it as a keyword argument.
    defaults.pop("decoupled_weight_decay", None)
    return adamw_cls(
        [
            dict(group, fused=True, foreach=False)
            for group in optimizer.param_groups
        ],
        **defaults,
    )


def adamw_fused_wrapper(original: Any, options: Mapping[str, Any]):
    """Enable fused AdamW when all parameters are eligible GPU/HCU float tensors."""
    fused_enabled = bool(options.get("fused", True))
    cuda_only = bool(options.get("cuda_only", True))

    @functools.wraps(original)
    def adamw_factory(*args: Any, **kwargs: Any):
        import torch

        if (
            not fused_enabled
            or "fused" in kwargs
            or "foreach" in kwargs
            or kwargs.get("differentiable", False)
            or (args and "params" in kwargs)
            or (not args and "params" not in kwargs)
            or (cuda_only and not torch.cuda.is_available())
        ):
            return original(*args, **kwargs)

        params, eligible = _prepare_params(args[0] if args else kwargs["params"])
        if args:
            args = (params, *args[1:])
        else:
            kwargs = {**kwargs, "params": params}
        if eligible:
            kwargs = {**kwargs, "fused": True}
        return original(*args, **kwargs)

    return adamw_factory


def fast_flatten_dense_tensors_wrapper(original: Any, options: Mapping[str, Any]):
    del options
    if getattr(original, "_turbo_physai_fast_flatten", False):
        return original

    @functools.wraps(original)
    def wrapped(tensors):
        import torch

        tensors = list(tensors)
        n_tensors = len(tensors)
        if n_tensors == 0:
            return original(tensors)
        if n_tensors == 1:
            return tensors[0].contiguous().view(-1)

        if torch.is_grad_enabled() and any(t.requires_grad for t in tensors):
            return original(tensors)

        first = tensors[0]
        dev = first.device
        dtype = first.dtype
        if dev.type == "cuda" and all(
            t.device == dev and t.dtype == dtype for t in tensors
        ):
            total = sum(t.numel() for t in tensors)
            flat = torch.empty(total, dtype=dtype, device=dev)
            offset = 0
            for tensor in tensors:
                numel = tensor.numel()
                if numel:
                    flat.narrow(0, offset, numel).copy_(tensor.contiguous().view(-1))
                    offset += numel
            return flat
        return original(tensors)

    wrapped._turbo_physai_fast_flatten = True
    return wrapped
