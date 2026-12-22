# Copyright (c) 2026 The FastWAM Authors
# SPDX-License-Identifier: MIT
# Adapted for TurboPhysAI: package imports, lazy compilation and legacy API compatibility.
# See third_party/licenses/FastWAM-MIT.txt and THIRD_PARTY_NOTICES.md.

from typing import Any, Optional

import torch

from fastwam.models.wan22.fastwam_optional_idm import (
    FastWAMOptionalIDM as _UpstreamFastWAMOptionalIDM,
)

from .fastwam import FastWAM
from .fastwam_idm import FastWAMIDM


class FastWAMOptionalIDM(_UpstreamFastWAMOptionalIDM, FastWAMIDM):
    """FastWAM variant where full-video IDM conditioning is optional."""

    @torch.no_grad()
    def infer_action(
        self,
        prompt: Optional[str],
        input_image: torch.Tensor,
        action_horizon: int,
        num_video_frames: Optional[int] = None,
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        negative_prompt: Optional[str] = None,
        text_cfg_scale: float = 1.0,
        num_inference_steps: int = 20,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
        tiled: bool = False,
        compile_action_infer: bool = False,
        action_infer_mode: str = "idm",
    ) -> dict[str, Any]:
        common_kwargs = dict(
            prompt=prompt,
            input_image=input_image,
            action_horizon=action_horizon,
            proprio=proprio,
            context=context,
            context_mask=context_mask,
            negative_prompt=negative_prompt,
            text_cfg_scale=text_cfg_scale,
            num_inference_steps=num_inference_steps,
            sigma_shift=sigma_shift,
            seed=seed,
            rand_device=rand_device,
            tiled=tiled,
            compile_action_infer=compile_action_infer,
        )
        if action_infer_mode == "idm":
            if num_video_frames is None:
                raise ValueError("`num_video_frames` is required for `action_infer_mode='idm'`.")
            return FastWAMIDM.infer_action(self, num_video_frames=num_video_frames, **common_kwargs)
        if action_infer_mode == "first_frame":
            return FastWAM.infer_action(self, **common_kwargs)
        raise ValueError("`action_infer_mode` must be one of: idm, first_frame.")
