# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Device-resident FlowMatchScheduler caches and GPU video loss weight."""

from __future__ import annotations

from collections.abc import Mapping
import functools
from typing import Any


def _get_schedule_on_device(scheduler: Any, device: Any):
    cache = getattr(scheduler, "_device_cache", None)
    if cache is None:
        cache = {}
        scheduler._device_cache = cache
    key = str(device)
    entry = cache.get(key)
    if entry is None:
        weights = getattr(scheduler, "linear_timesteps_weights", None)
        entry = (
            scheduler.timesteps.to(device=device),
            scheduler.sigmas.to(device=device),
            weights.to(device=device) if weights is not None else None,
        )
        cache[key] = entry
    return entry


def scheduler_init_wrapper(original: Any, options: Mapping[str, Any]):
    del options

    @functools.wraps(original)
    def wrapped(self, *args: Any, **kwargs: Any):
        result = original(self, *args, **kwargs)
        self._device_cache = {}
        return result

    return wrapped


def scheduler_set_timesteps_wrapper(original: Any, options: Mapping[str, Any]):
    del options

    @functools.wraps(original)
    def wrapped(self, *args: Any, **kwargs: Any):
        result = original(self, *args, **kwargs)
        self._device_cache = {}
        return result

    return wrapped


def scheduler_add_noise(self, original_samples, noise, timestep):
    import torch

    if isinstance(timestep, torch.Tensor) and timestep.device.type != "cpu":
        timesteps_dev, sigmas_dev, _ = _get_schedule_on_device(self, timestep.device)
        timestep_id = torch.argmin((timesteps_dev - timestep).abs())
        sigma = (
            sigmas_dev.index_select(0, timestep_id.view(1))
            .squeeze(0)
            .to(device=original_samples.device)
        )
    else:
        if isinstance(timestep, torch.Tensor):
            timestep = timestep.cpu()
        timestep_id = torch.argmin((self.timesteps - timestep).abs())
        sigma = self.sigmas[timestep_id]
    return (1 - sigma) * original_samples + sigma * noise


def scheduler_training_weight(self, timestep):
    import torch

    if isinstance(timestep, torch.Tensor):
        timesteps_dev, _, weights_dev = _get_schedule_on_device(self, timestep.device)
        if weights_dev is not None:
            timestep_id = torch.argmin((timesteps_dev - timestep).abs())
            return weights_dev.index_select(0, timestep_id.view(1)).squeeze(0)
    timestep_id = torch.argmin(
        (self.timesteps - timestep.to(self.timesteps.device)).abs()
    )
    return self.linear_timesteps_weights[timestep_id]


def video_loss_weight_wrapper(original: Any, options: Mapping[str, Any]):
    del options
    normalize_simple_wam_cfg = original.__globals__.get("normalize_simple_wam_cfg")

    @functools.wraps(original)
    def wrapped(self, timestep):
        import torch

        mask = getattr(self, "_simple_wam_pure_mask", None)
        if mask is not None:
            shared = (
                torch.as_tensor(
                    self.scheduler.training_weight(self._simple_wam_shared_timestep),
                    dtype=torch.float32,
                )
                .to(device=mask.device)
                .reshape(())
            )
            cfg = getattr(self, "simple_wam_cfg", None)
            if cfg is None and callable(normalize_simple_wam_cfg):
                cfg = normalize_simple_wam_cfg()
            pure_w = float((cfg or {})["pure_noise_video_loss_weight"])
            return torch.where(
                mask,
                torch.full(
                    (mask.shape[0],), pure_w, device=mask.device, dtype=torch.float32
                ),
                shared.expand(mask.shape[0]),
            )
        weight = self.scheduler.training_weight(timestep)
        pure = getattr(self, "_simple_wam_pure_step", None)
        if pure is not None:
            weight = torch.full_like(
                torch.as_tensor(weight, dtype=torch.float32), float(pure)
            )
        return weight

    return wrapped
