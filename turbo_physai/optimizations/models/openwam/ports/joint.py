# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Thin guard around DualSystemSelfAttnArchitecture.forward."""

from __future__ import annotations

import functools


def DualSystemSelfAttnArchitecture_forward_wrapper(original, options):
    @functools.wraps(original)
    def wrapped(
        self,
        noisy_actions,
        action_timestep,
        *args,
        use_gradient_checkpointing: bool = False,
        use_gradient_checkpointing_offload: bool = False,
        **pipeline_inputs,
    ):
        from .. import deferred_gather
        from ..sac import active as sac_active
        from ..settings import initialize

        initialize()

        ab = self.action_backbone
        if noisy_actions is None or ab is None:
            if self.training and sac_active():
                raise ValueError(
                    "Complete SAC requires the joint video/action training path"
                )
            # Only the joint loop waits per layer for deferred_gather.
            deferred_gather.finish()
        elif (
            getattr(self, "_compiled_mot_run_joint_loop", None) is not None
            and not use_gradient_checkpointing
            and not use_gradient_checkpointing_offload
        ):
            deferred_gather.finish()
        return original(
            self,
            noisy_actions,
            action_timestep,
            *args,
            use_gradient_checkpointing=use_gradient_checkpointing,
            use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
            **pipeline_inputs,
        )

    wrapped.__openwam_group__ = "openwam.architecture"
    wrapped.__openwam_options__ = options
    return wrapped
