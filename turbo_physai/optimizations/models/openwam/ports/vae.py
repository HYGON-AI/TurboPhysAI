# Modified by Hygon Information Technology Co., Ltd., 2026.
# Derived from OpenWAM 0c9ed80d80af1d0c5f4148afe65cc7f462ec3995.
# SPDX-License-Identifier: Apache-2.0

"""Wan VAE layout (channels_last_3d) and RMS_norm/SiLU pointwise wrappers."""

from __future__ import annotations

import functools

import torch
from torch import nn
import torch.nn.functional as F
from einops import rearrange
from openwam.model.video_backbone.wan.models.vae import (
    CACHE_T,
    CausalConv3d,
    RMS_norm,
    check_is_instance,
)

from ..settings import enabled, initialize, port_wrapper as _port_wrapper


def _layout(x):
    if not enabled("vae_channels_last"):
        return x
    if x.ndim == 5:
        from ..vae_layout import channels_last

        return channels_last(x)
    if x.ndim == 4:
        from turbo_physai.optimizations.common.pytorch.memory_format import (
            to_channels_last,
        )

        return to_channels_last(x, force=True)
    return x


def _clone_cache(x):
    if enabled("vae_channels_last") and x.ndim == 5:
        return x.clone(memory_format=torch.channels_last_3d)
    return x.clone()


def CausalConv3d_forward(self, x, cache_x=None):
    padding = list(self._padding)
    if cache_x is not None and self._padding[4] > 0:
        cache_x = cache_x.to(x.device)
        x = torch.cat([cache_x, x], dim=2)
        padding[4] -= cache_x.shape[2]
    x = _layout(F.pad(x, padding))
    return _layout(nn.Conv3d.forward(self, x))


CausalConv3d_forward_wrapper = _port_wrapper(
    CausalConv3d_forward,
    "openwam.model.video_backbone.wan.models.vae.CausalConv3d.forward",
    "openwam.compute",
)


def RMS_norm_forward(self, x):
    if enabled("vae_pointwise_compile") or enabled("vae_rms_rsqrt"):
        from .. import pointwise

        return pointwise.vae_normalize(
            x, self.gamma, self.bias, 1 if self.channel_first else -1, self.scale
        )
    return (
        F.normalize(x, dim=(1 if self.channel_first else -1)) * self.scale * self.gamma
        + self.bias
    )


RMS_norm_forward_wrapper = _port_wrapper(
    RMS_norm_forward,
    "openwam.model.video_backbone.wan.models.vae.RMS_norm.forward",
    "openwam.compute",
)


def Resample_forward(self, x, feat_cache=None, feat_idx=[0]):
    b, c, t, h, w = x.size()
    if self.mode == "upsample3d" and feat_cache is not None:
        idx = feat_idx[0]
        if feat_cache[idx] is None:
            feat_cache[idx] = "Rep"
            feat_idx[0] += 1
        else:
            cache_x = _clone_cache(x[:, :, -CACHE_T:, :, :])
            if (
                cache_x.shape[2] < 2
                and feat_cache[idx] is not None
                and feat_cache[idx] != "Rep"
            ):
                cache_x = torch.cat(
                    [
                        feat_cache[idx][:, :, -1, :, :]
                        .unsqueeze(2)
                        .to(cache_x.device),
                        cache_x,
                    ],
                    dim=2,
                )
            if (
                cache_x.shape[2] < 2
                and feat_cache[idx] is not None
                and feat_cache[idx] == "Rep"
            ):
                cache_x = torch.cat(
                    [torch.zeros_like(cache_x).to(cache_x.device), cache_x], dim=2
                )
            x = (
                self.time_conv(x)
                if feat_cache[idx] == "Rep"
                else self.time_conv(x, feat_cache[idx])
            )
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
            x = x.reshape(b, 2, c, t, h, w)
            x = torch.stack((x[:, 0, :, :, :, :], x[:, 1, :, :, :, :]), 3)
            x = x.reshape(b, c, t * 2, h, w)
    t = x.shape[2]
    x = rearrange(x, "b c t h w -> (b t) c h w")
    x = self.resample(_layout(x))
    x = _layout(rearrange(x, "(b t) c h w -> b c t h w", t=t))

    if self.mode == "downsample3d" and feat_cache is not None:
        idx = feat_idx[0]
        if feat_cache[idx] is None:
            feat_cache[idx] = _clone_cache(x)
            feat_idx[0] += 1
        else:
            cache_x = _clone_cache(x[:, :, -1:, :, :])
            x = self.time_conv(torch.cat([feat_cache[idx][:, :, -1:, :, :], x], 2))
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
    return x, feat_cache, feat_idx


Resample_forward_wrapper = _port_wrapper(
    Resample_forward,
    "openwam.model.video_backbone.wan.models.vae.Resample.forward",
    "openwam.compute",
)


def ResidualBlock_forward(self, x, feat_cache=None, feat_idx=[0]):
    h = self.shortcut(x)
    skip_silu = False
    for layer_id, layer in enumerate(self.residual):
        if skip_silu:
            skip_silu = False
            continue
        if (
            (enabled("vae_pointwise_compile") or enabled("vae_rms_rsqrt"))
            and isinstance(layer, RMS_norm)
            and layer_id + 1 < len(self.residual)
            and isinstance(self.residual[layer_id + 1], nn.SiLU)
        ):
            from .. import pointwise

            x = pointwise.vae_normalize(
                x,
                layer.gamma,
                layer.bias,
                1 if layer.channel_first else -1,
                layer.scale,
                apply_silu=True,
            )
            x = _layout(x)
            skip_silu = True
            continue
        if check_is_instance(layer, CausalConv3d) and feat_cache is not None:
            x = _layout(x)
            idx = feat_idx[0]
            cache_x = _clone_cache(x[:, :, -CACHE_T:, :, :])
            if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                cache_x = torch.cat(
                    [
                        feat_cache[idx][:, :, -1, :, :]
                        .unsqueeze(2)
                        .to(cache_x.device),
                        cache_x,
                    ],
                    dim=2,
                )
            x = layer(x, feat_cache[idx])
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
        else:
            x = layer(x)
    return _layout(x + h), feat_cache, feat_idx


ResidualBlock_forward_wrapper = _port_wrapper(
    ResidualBlock_forward,
    "openwam.model.video_backbone.wan.models.vae.ResidualBlock.forward",
    "openwam.compute",
)


def patchify_wrapper(original, options):
    @functools.wraps(original)
    def wrapped(*args, **kwargs):
        initialize()
        return _layout(original(*args, **kwargs))

    wrapped.__openwam_group__ = "openwam.compute"
    wrapped.__openwam_options__ = options
    return wrapped


def WanVideoVAE_encode_entry_wrapper(original, options):
    @functools.wraps(original)
    def wrapped(self, videos, device, *args, **kwargs):
        initialize()
        out = original(self, _layout(videos.to(device)), device, *args, **kwargs)
        if isinstance(out, torch.Tensor) and not out.is_contiguous():
            out = out.contiguous()
        return out

    wrapped.__openwam_group__ = "openwam.compute"
    wrapped.__openwam_options__ = options
    return wrapped
