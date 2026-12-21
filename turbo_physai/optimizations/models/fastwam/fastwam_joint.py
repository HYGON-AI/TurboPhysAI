# Copyright (c) 2026 The FastWAM Authors
# SPDX-License-Identifier: MIT
# Adapted for TurboPhysAI: package imports, lazy compilation and legacy API compatibility.
# See third_party/licenses/FastWAM-MIT.txt and THIRD_PARTY_NOTICES.md.

import functools
import inspect
from typing import Any

import torch

from fastwam.models.wan22.fastwam_joint import FastWAMJoint as _UpstreamFastWAMJoint
from fastwam.utils.logging_config import get_logger

from .compile import inference_compile
from .fastwam import FastWAM

logger = get_logger(__name__)


class FastWAMJoint(_UpstreamFastWAMJoint, FastWAM):
    """FastWAM variant where action attends to all video latent tokens."""

    @torch.no_grad()
    @inference_compile
    @functools.wraps(_UpstreamFastWAMJoint.infer_joint)
    def infer_joint(self, *args, **kwargs) -> dict[str, Any]:
        bound = inspect.signature(_UpstreamFastWAMJoint.infer_joint).bind(self, *args, **kwargs)
        bound.apply_defaults()
        if bound.arguments["test_action_with_infer_action"]:
            logger.warning(
                "`FastWAMJoint.infer_joint` ignores `test_action_with_infer_action=True` "
                "and always runs with `test_action_with_infer_action=False`."
            )
        call_kwargs = dict(bound.arguments)
        call_kwargs.pop("self")
        call_kwargs["test_action_with_infer_action"] = False
        return FastWAM.infer_joint(self, **call_kwargs)

    infer_action = inference_compile(_UpstreamFastWAMJoint.infer_action)
