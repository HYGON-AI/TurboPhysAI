# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Batch independent videos through the frozen Wan 2.2 VAE encoder."""

import functools


def batch_encode_wrapper(original, options):
    micro_batch_size = options.get("micro_batch_size")
    if micro_batch_size is not None and (
        isinstance(micro_batch_size, bool) or not isinstance(micro_batch_size, int) or micro_batch_size < 1
    ):
        raise ValueError("LoopWAM VAE micro_batch_size must be a positive integer")

    @functools.wraps(original)
    def encode_video_latents(self, video_tensor, tiled=False, tile_size=(30, 52), tile_stride=(15, 26)):
        import torch
        from fastwam.models.wan22.wan_video_vae import VideoVAE38_, WanVideoVAE38

        vae = self.vae
        if (
            micro_batch_size == 1
            or tiled
            or not isinstance(video_tensor, torch.Tensor)
            or video_tensor.ndim != 5
            or video_tensor.shape[0] < 2
            or type(vae) is not WanVideoVAE38
            or type(vae.model) is not VideoVAE38_
            or vae.model.training
        ):
            return original(self, video_tensor, tiled, tile_size, tile_stride)

        # Each call retains the native temporal chunking and resets its causal
        # cache. Re-stack per sample as before, including a partial final chunk.
        with torch.no_grad():
            if micro_batch_size is None or video_tensor.shape[0] <= micro_batch_size:
                return vae.single_encode(video_tensor, self.device).contiguous()
            latents = []
            for videos in video_tensor.split(micro_batch_size):
                latents.extend(vae.single_encode(videos, self.device).unbind(0))
            return torch.stack(latents).contiguous()

    return encode_video_latents
