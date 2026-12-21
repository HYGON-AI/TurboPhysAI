# Copyright (c) 2026 The FastWAM Authors
# SPDX-License-Identifier: MIT
# Adapted for TurboPhysAI: package imports, lazy compilation and legacy API compatibility.
# See third_party/licenses/FastWAM-MIT.txt and THIRD_PARTY_NOTICES.md.

import torch
import torch.nn.functional as F

try:
    from .vae_cat import temporal_cat
except ModuleNotFoundError as exc:
    if exc.name != "triton":
        raise

    def temporal_cat(a, b):
        return torch.cat([a, b], dim=2)


from fastwam.models.wan22.wan_video_vae import patchify
from .compile import compile_hotpath


def causal_conv(self, x, cache_x=None):
    padding = list(self._padding)

    if cache_x is not None and self._padding[4] > 0:
        cache_x = cache_x.to(
            device=x.device,
            memory_format=torch.channels_last_3d,
        )
        x = temporal_cat(cache_x, x)
        padding[4] -= cache_x.shape[2]

    x = F.pad(x, padding)
    x = x.contiguous(memory_format=torch.channels_last_3d)
    return torch.nn.Conv3d.forward(self, x)


@torch.library.custom_op("turbo_fastwam::pool_ct", mutates_args=())
def _pool_ct(x: torch.Tensor) -> torch.Tensor:
    if x.ndim != 5 or x.shape[3] % 2 != 0 or x.shape[4] % 2 != 0:
        raise ValueError(f"pool_ct expects 5D tensor with even H and W, got shape {tuple(x.shape)}")
    n, c, t, h, w = x.shape
    pooled = x.reshape(n, c, t, h // 2, 2, w // 2, 2).mean((4, 6))
    return pooled.reshape(n, c * t, 1, h // 2, w // 2).contiguous()


@_pool_ct.register_fake
def _pool_ct_fake(x):
    if x.ndim != 5 or x.shape[3] % 2 != 0 or x.shape[4] % 2 != 0:
        raise ValueError(f"pool_ct expects 5D tensor with even H and W, got shape {tuple(x.shape)}")
    n, c, t, h, w = x.shape
    return x.new_empty(n, c * t, 1, h // 2, w // 2)


def wrap_avg_down(original, options):
    def forward(self, x):
        if (
            not torch.is_grad_enabled()
            and self.factor_t == 2
            and self.factor_s == 2
            and self.group_size == 4
            and x.shape[2] == 2
        ):
            return _pool_ct(x)
        return original(self, x)

    return forward


def encode_videos(
    self,
    videos,
    device,
    tiled=False,
    tile_size=(34, 34),
    tile_stride=(18, 16),
    batch_size=None,
):
    if tiled:
        raise NotImplementedError("Tiled encoding is not allowed yet.")
    chunk_size = max(1, int(getattr(self, "encode_batch_size", 4) if batch_size is None else batch_size))

    if isinstance(videos, torch.Tensor) and videos.ndim == 5:
        total = videos.shape[0]
        if total == 0:
            raise ValueError("`videos` batch is empty.")
        if total <= chunk_size:
            return self.single_encode(videos, device)
        hidden_states = []
        for start in range(0, total, chunk_size):
            hidden_states.append(self.single_encode(videos[start : start + chunk_size], device))
        return torch.cat(hidden_states, dim=0)

    if isinstance(videos, (list, tuple)) and len(videos) > 0:
        first = videos[0]
        if (
            isinstance(first, torch.Tensor)
            and first.ndim == 4
            and all(isinstance(v, torch.Tensor) and v.shape == first.shape for v in videos)
        ):
            hidden_states = []
            for start in range(0, len(videos), chunk_size):
                chunk = torch.stack(videos[start : start + chunk_size], dim=0)
                hidden_states.append(self.single_encode(chunk, device))
            return hidden_states[0] if len(hidden_states) == 1 else torch.cat(hidden_states, dim=0)

    return torch.stack([self.single_encode(video.unsqueeze(0), device).squeeze(0) for video in videos])


@compile_hotpath
def encode_vae38(self, x, scale):
    self.clear_cache()
    x = patchify(x, patch_size=2)
    t = x.shape[2]
    iter_ = 1 + (t - 1) // 4
    for i in range(iter_):
        self._enc_conv_idx = [0]
        if i == 0:
            out, self._enc_feat_map, self._enc_conv_idx = self.encoder(
                x[:, :, :1, :, :], feat_cache=self._enc_feat_map, feat_idx=self._enc_conv_idx
            )
        else:
            out_, self._enc_feat_map, self._enc_conv_idx = self.encoder(
                x[:, :, 1 + 4 * (i - 1) : 1 + 4 * i, :, :],
                feat_cache=self._enc_feat_map,
                feat_idx=self._enc_conv_idx,
            )
            out = torch.cat([out, out_], 2)
    mu, log_var = self.conv1(out).chunk(2, dim=1)
    if isinstance(scale[0], torch.Tensor):
        mu = (mu - scale[0].to(dtype=mu.dtype, device=mu.device).view(1, self.z_dim, 1, 1, 1)) * scale[1].to(
            dtype=mu.dtype, device=mu.device
        ).view(1, self.z_dim, 1, 1, 1)
    else:
        mu = (mu - scale[0]) * scale[1]
    self.clear_cache()
    return mu
