# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Batched Wan2.2 VAE encoding and zero-error frame-0 latent reuse."""

from __future__ import annotations

from collections.abc import Mapping
import functools
import os
from typing import Any


def wan_vae_encode_wrapper(original: Any, options: Mapping[str, Any]):
    del options

    @functools.wraps(original)
    def wrapped(
        self,
        videos,
        device,
        tiled=False,
        tile_size=(34, 34),
        tile_stride=(18, 16),
        batch_encode=False,
    ):
        import torch

        if (
            not batch_encode
            and not getattr(self, "use_parallel", False)
            and isinstance(videos, (list, tuple))
            and len(videos) > 1
            and all(
                isinstance(v, torch.Tensor) and v.shape == videos[0].shape
                for v in videos
            )
        ):
            videos = torch.stack(list(videos))
            batch_encode = True
        elif (
            isinstance(videos, torch.Tensor)
            and videos.ndim == 5
            and not tiled
            and not getattr(self, "use_parallel", False)
            and os.getenv("KAIROS_VAE_CHANNELS_LAST_3D") == "1"
        ):
            batch_encode = True
        elif batch_encode and isinstance(videos, (list, tuple)):
            videos = torch.stack(list(videos))
        return original(
            self,
            videos,
            device,
            tiled=tiled,
            tile_size=tile_size,
            tile_stride=tile_stride,
            batch_encode=batch_encode,
        )

    return wrapped


def image_embedder_fused_init_wrapper(original: Any, options: Mapping[str, Any]):
    del options

    @functools.wraps(original)
    def wrapped(self, *args: Any, **kwargs: Any):
        result = original(self, *args, **kwargs)
        existing = tuple(getattr(self, "input_params", ()))
        extra = ("input_latents", "input_video", "vace_reference_image")
        merged = list(existing)
        for name in extra:
            if name not in merged:
                merged.append(name)
        self.input_params = tuple(merged)
        return result

    return wrapped


def image_embedder_fused_process(
    self,
    pipe,
    input_image,
    latents,
    height,
    width,
    tiled,
    tile_size,
    tile_stride,
    input_latents=None,
    input_video=None,
    vace_reference_image=None,
):
    fuse_vae_embedding_in_latents = pipe.dit.video_dit.fuse_vae_embedding_in_latents
    if input_image is None or not fuse_vae_embedding_in_latents:
        return {}
    if not isinstance(input_image, (list, tuple)):
        input_image = [input_image]

    is_multi_history = (
        isinstance(input_image, (list, tuple))
        and len(input_image) > 0
        and isinstance(input_image[0], (list, tuple))
        and len(input_image[0]) > 1
    )
    is_video_first_frame = (
        input_video is not None
        and isinstance(input_video, (list, tuple))
        and len(input_video) == len(input_image)
        and all(
            isinstance(vid, (list, tuple))
            and len(vid) > 0
            and (
                (img[0] if isinstance(img, (list, tuple)) and len(img) == 1 else img)
                is vid[0]
            )
            for img, vid in zip(input_image, input_video)
        )
    )
    can_reuse_first_frame = (
        is_video_first_frame
        and input_latents is not None
        and vace_reference_image is None
        and pipe.vae2 is None
        and not is_multi_history
        and all(
            getattr(
                img[0] if isinstance(img, (list, tuple)) else img,
                "size",
                None,
            )
            == (width, height)
            for img in input_image
        )
    )

    if can_reuse_first_frame:
        z = input_latents[:, :, :1].to(dtype=pipe.torch_dtype, device=pipe.device)
        z_2 = None
    else:
        pipe.load_models_to_device(self.onload_model_names)
        if is_multi_history:
            resized_input_image = [
                [vi.resize((width, height)) for vi in v] for v in input_image
            ]
            v = pipe.preprocess_video(resized_input_image)
            z = pipe.vae.encode(
                v,
                device=pipe.device,
                tiled=tiled,
                tile_size=tile_size,
                tile_stride=tile_stride,
            )
            z_2 = (
                pipe.vae2.encode(
                    v,
                    device=pipe.device,
                    tiled=tiled,
                    tile_size=tile_size,
                    tile_stride=tile_stride,
                )
                if pipe.vae2 is not None
                else None
            )
        else:
            images = []
            for image in input_image:
                if isinstance(image, (list, tuple)):
                    assert len(image) == 1
                    image = image[0]
                images.append(
                    pipe.preprocess_image(image.resize((width, height))).transpose(0, 1)
                )
            z = pipe.vae.encode(
                images,
                device=pipe.device,
                tiled=tiled,
                tile_size=tile_size,
                tile_stride=tile_stride,
            )
            z_2 = (
                pipe.vae2.encode(
                    images,
                    device=pipe.device,
                    tiled=tiled,
                    tile_size=tile_size,
                    tile_stride=tile_stride,
                )
                if pipe.vae2 is not None
                else None
            )

    t = z.shape[2]
    latents[:, :, 0:t] = z
    if pipe.vae2 is not None:
        return {
            "latents": latents,
            "fuse_vae_embedding_in_latents": True,
            "first_frame_latents": z,
            "first_frame_latents_2": z_2,
        }
    return {
        "latents": latents,
        "fuse_vae_embedding_in_latents": True,
        "first_frame_latents": z,
    }


def vae_patchify_wrapper(original, options):
    import torch

    @functools.wraps(original)
    def wrapped(*args, **kwargs):
        x = original(*args, **kwargs)
        if x.ndim == 5 and os.getenv("KAIROS_VAE_CHANNELS_LAST_3D") == "1":
            return x.contiguous(memory_format=torch.channels_last_3d)
        return x

    return wrapped


def vae_encoder_layout_wrapper(original, options):
    import torch

    @functools.wraps(original)
    def wrapped(self, x, scale):
        if os.getenv("KAIROS_VAE_CHANNELS_LAST_3D") == "1":
            for module in (self.encoder, self.conv1):
                for layer in module.modules():
                    if isinstance(layer, torch.nn.Conv3d):
                        fmt = torch.channels_last_3d
                    elif isinstance(layer, torch.nn.Conv2d):
                        fmt = torch.channels_last
                    else:
                        continue
                    if not layer.weight.is_contiguous(memory_format=fmt):
                        layer.weight.data = layer.weight.detach().contiguous(
                            memory_format=fmt
                        )
        return original(self, x, scale)

    return wrapped
