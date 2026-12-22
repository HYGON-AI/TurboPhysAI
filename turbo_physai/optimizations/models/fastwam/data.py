# Copyright (c) 2026 The FastWAM Authors
# SPDX-License-Identifier: MIT
# Adapted for TurboPhysAI: package imports, lazy compilation and legacy API compatibility.
# See third_party/licenses/FastWAM-MIT.txt and THIRD_PARTY_NOTICES.md.

from collections import OrderedDict
from functools import wraps
from inspect import signature

import torch
from hydra.utils import instantiate
from omegaconf import DictConfig
from torchvision.transforms import Resize

from fastwam.datasets.lerobot.base_lerobot_dataset import BaseLerobotDataset
from fastwam.datasets.lerobot.processors.fastwam_processor import FastWAMProcessor
from fastwam.datasets.lerobot.robot_video_dataset import RobotVideoDataset as BaseVideoDataset
from fastwam.datasets.lerobot.transforms.image import ToTensor
from .video import decode_video_frames


def query_videos(self, query_timestamps, ep_idx):
    result = {}
    for key, timestamps in query_timestamps.items():
        path = self.root / self.meta.get_video_file_path(ep_idx, key)
        frames = decode_video_frames(
            path,
            timestamps,
            self.tolerance_s,
            self.video_backend,
            return_uint8=getattr(self, "_fastwam_uint8", False),
        )
        result[key] = frames.squeeze(0)
    return result


class PixelDataset(BaseLerobotDataset):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for dataset in self.multi_dataset._datasets:
            dataset._fastwam_uint8 = True

    def _get_image(self, meta, lerobot_sample):
        image = lerobot_sample[meta["lerobot_key"]]
        if image.dtype != torch.uint8:
            return super()._get_image(meta, lerobot_sample)
        return image.unsqueeze(0) if image.ndim == 3 else image


class SparsePixelDataset(PixelDataset):
    presample_images = True


def supports_sparse_images(processor, training):
    if type(processor) is not FastWAMProcessor:
        return False
    transforms = processor.train_transforms if training else processor.val_transforms
    groups = transforms.values() if isinstance(transforms, dict) else [transforms]
    return all(type(op) in (ToTensor, Resize) for group in groups for op in group)


class RobotVideoDataset(BaseVideoDataset):
    @wraps(BaseVideoDataset.__init__)
    def __init__(self, *args, **kwargs):
        bound = signature(BaseVideoDataset.__init__).bind(self, *args, **kwargs)
        bound.apply_defaults()
        options = bound.arguments
        processor = options["processor"]
        if isinstance(processor, DictConfig):
            processor = options["processor"] = instantiate(processor)
        sparse = supports_sparse_images(processor, options["is_training_set"])
        self.base_dataset_cls = SparsePixelDataset if sparse else PixelDataset
        self._text_contexts = OrderedDict()
        BaseVideoDataset.__init__(*bound.args, **bound.kwargs)

    def _get_cached_text_context(self, prompt):
        if prompt not in self._text_contexts:
            context, mask = super()._get_cached_text_context(prompt)
            context[~mask] = 0
            self._text_contexts[prompt] = context
            if len(self._text_contexts) > 64:
                self._text_contexts.popitem(last=False)
        self._text_contexts.move_to_end(prompt)
        context = self._text_contexts[prompt]
        return context.clone(), torch.ones(context.shape[0], dtype=torch.bool)
