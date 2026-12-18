# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Compile only stateless tensor expressions, outside ZeRO/checkpoint orchestration."""

from functools import lru_cache

import torch
import torch.nn.functional as F

from turbo_physai.optimizations.common.pytorch.rotary import rotate_complex_real
from turbo_physai.optimizations.models.openwam import (
    compile_disabled,
    enabled,
    inductor_options,
)
from turbo_physai.optimizations.models.openwam.sac import dispatcher


@lru_cache(maxsize=None)
def _compiled(fn):
    return torch.compile(fn, dynamic=True, fullgraph=True)


@dispatcher
def _run(fn, *args):
    from turbo_physai.optimizations.models.openwam.sac import (
        extras_enabled,
        run_pointwise,
    )

    if extras_enabled():
        return run_pointwise(fn, *args)
    if torch.compiler.is_compiling() and enabled("global_compile"):
        # The enclosing block already compiles this expression. A nested
        # dispatch would specialize this shared helper for every expression.
        return fn(*args)
    if args[0].is_cuda and enabled("pointwise_compile") and not compile_disabled():
        return _compiled(fn)(*args)
    return fn(*args)


def _rms(x, weight, eps):
    normed = x.float() * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + eps)
    return normed.to(x.dtype) * weight


def rms_norm(x, weight, eps):
    if enabled("lightop_norm"):
        from turbo_physai.optimizations.models.openwam.norms import lightop_rms_norm

        result = lightop_rms_norm(x, weight, eps)
        if result is not None:
            return result
    return _run(_rms, x, weight, eps)


def _vae_norm_value(x, gamma, bias, dim, scale):
    return F.normalize(x, dim=dim) * scale * gamma + bias


def _vae_norm_silu_value(x, gamma, bias, dim, scale):
    return F.silu(_vae_norm_value(x, gamma, bias, dim, scale))


def _vae_norm_rsqrt_value(x, gamma, bias, dim, scale):
    xf = x.float()
    inv_norm = torch.rsqrt(xf.pow(2).sum(dim=dim, keepdim=True).clamp_min(1e-24))
    return (xf * inv_norm).to(x.dtype) * scale * gamma + bias


def _vae_norm_rsqrt_silu_value(x, gamma, bias, dim, scale):
    return F.silu(_vae_norm_rsqrt_value(x, gamma, bias, dim, scale))


def _vae_norm_fn(apply_silu: bool, use_rsqrt: bool):
    if use_rsqrt:
        return _vae_norm_rsqrt_silu_value if apply_silu else _vae_norm_rsqrt_value
    return _vae_norm_silu_value if apply_silu else _vae_norm_value


@lru_cache(maxsize=None)
def _compiled_vae_norm(dim, scale, rank, apply_silu, use_rsqrt=False):
    normalize = _vae_norm_fn(apply_silu, use_rsqrt)
    return torch.compile(
        normalize, dynamic=True, fullgraph=True, options=inductor_options()
    )


def vae_normalize(x, gamma, bias, dim, scale, apply_silu=False):
    use_rsqrt = enabled("vae_rms_rsqrt")
    if torch.compiler.is_compiling() and enabled("global_compile"):
        return _vae_norm_fn(apply_silu, use_rsqrt)(x, gamma, bias, dim, scale)
    if x.is_cuda and enabled("vae_pointwise_compile") and not compile_disabled():
        from torch._dynamo import mark_static

        if (
            x.ndim == 5
            and dim == 1
            and x.is_contiguous(memory_format=torch.channels_last_3d)
        ):
            # Unit dimensions may carry different equivalent strides after
            # resampling. Use a metadata view to share the compiled graph.
            n, c, t, h, w = x.shape
            x = x.as_strided((n, c, t, h, w), (c * t * h * w, 1, h * w * c, w * c, c))
        # Keep the reduction width constant while sharing graphs across the
        # encoder's spatial/temporal shapes, without changing global limits.
        mark_static(x, dim)
        mark_static(gamma)
        if isinstance(bias, torch.Tensor):
            mark_static(bias)
        return _compiled_vae_norm(dim, scale, x.ndim, apply_silu, use_rsqrt)(
            x, gamma, bias, dim, scale
        )
    return _vae_norm_fn(apply_silu, use_rsqrt)(x, gamma, bias, dim, scale)


def _modulate(x, shift, scale):
    return x * (1 + scale) + shift


def modulate(x, shift, scale):
    return _run(_modulate, x, shift, scale)


def _gate(x, gate_value, residual):
    return x + gate_value * residual


def gate(x, gate_value, residual):
    return _run(_gate, x, gate_value, residual)


def _rotate(x, freqs):
    return rotate_complex_real(x, freqs, work_dtype=torch.float64)


def rotate(x, freqs):
    return _run(_rotate, x, freqs)
