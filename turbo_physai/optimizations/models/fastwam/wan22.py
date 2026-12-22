# Copyright (c) 2026 The FastWAM Authors
# SPDX-License-Identifier: MIT
# Adapted for TurboPhysAI: package imports, lazy compilation and legacy API compatibility.
# See third_party/licenses/FastWAM-MIT.txt and THIRD_PARTY_NOTICES.md.

import functools
import threading

import torch
from fastwam.models.wan22 import wan22 as _upstream_wan22
from fastwam.models.wan22.wan22 import Wan22Core as _UpstreamWan22Core
from fastwam.utils.logging_config import get_logger

from .loader import load_wan22_ti2v_5b_components

logger = get_logger(__name__)
_WAN22_LOCK = threading.RLock()


class Wan22Core(_UpstreamWan22Core):
    """Optimized Wan22Core inheriting upstream logic with VAE, device-sync and checkpoint fixes."""

    @classmethod
    @functools.wraps(_UpstreamWan22Core.from_wan22_pretrained.__func__)
    def from_wan22_pretrained(cls, *args, **kwargs):
        with _WAN22_LOCK:
            orig_loader = _upstream_wan22.load_wan22_ti2v_5b_components
            _upstream_wan22.load_wan22_ti2v_5b_components = load_wan22_ti2v_5b_components
            try:
                return super().from_wan22_pretrained(*args, **kwargs)
            finally:
                _upstream_wan22.load_wan22_ti2v_5b_components = orig_loader

    def to(self, *args, **kwargs):
        torch.nn.Module.to(self, *args, **kwargs)
        self.dit.to(*args, **kwargs)
        if self.text_encoder is not None:
            self.text_encoder.to(*args, **kwargs)
        self.vae.to(*args, **kwargs)
        device, dtype, _, _ = torch._C._nn._parse_to(*args, **kwargs)
        if device is not None:
            self.device = device
        if dtype is not None:
            self.torch_dtype = dtype
        return self

    @torch.no_grad()
    def _encode_video_latents(self, video_tensor, tiled=False, tile_size=(30, 52), tile_stride=(15, 26)):
        return self.vae.encode(
            video_tensor,
            device=self.device,
            tiled=tiled,
            tile_size=tile_size,
            tile_stride=tile_stride,
        )

    @torch.no_grad()
    def _encode_input_image_latents_tensor(
        self, input_image: torch.Tensor, tiled=False, tile_size=(30, 52), tile_stride=(15, 26)
    ):
        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        if input_image.ndim != 4 or input_image.shape[0] != 1 or input_image.shape[1] != 3:
            raise ValueError(
                f"`input_image` must have shape [1,3,H,W] or [3,H,W], got {tuple(input_image.shape)}"
            )
        image = input_image.to(device=self.device)[0].unsqueeze(1)
        z = self.vae.encode([image], device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
        if isinstance(z, list):
            z = z[0].unsqueeze(0)
        return z

    def build_inputs(self, sample, tiled: bool = False):
        video = sample["video"]
        if (
            isinstance(video, torch.Tensor)
            and video.ndim == 5
            and video.shape[1] == 3
            and "action" in sample
            and video.shape[2] <= 1
        ):
            raise ValueError("Video with action must contain more than one frame.")
        return super().build_inputs(sample, tiled=tiled)

    def load_checkpoint(self, path, optimizer=None):
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(payload, dict) or "dit" not in payload:
            raise ValueError(f"Checkpoint missing `dit` key: {path}")
        incompatible = self.dit.load_state_dict(payload["dit"], strict=False)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            logger.warning(
                "Loaded `dit` checkpoint from %s with mismatched keys: missing=%s, unexpected=%s",
                path,
                incompatible.missing_keys[:10],
                incompatible.unexpected_keys[:10],
            )
        if optimizer is not None and "optimizer" in payload:
            optimizer.load_state_dict(payload["optimizer"])
        return payload
