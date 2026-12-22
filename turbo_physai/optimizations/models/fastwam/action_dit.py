# Copyright (c) 2026 The FastWAM Authors
# SPDX-License-Identifier: MIT
# Adapted for TurboPhysAI: package imports, lazy compilation and legacy API compatibility.
# See third_party/licenses/FastWAM-MIT.txt and THIRD_PARTY_NOTICES.md.

import functools
import threading
from pathlib import Path
from typing import Any, Optional

import torch
from fastwam.models.wan22 import action_dit as _upstream_action_dit
from fastwam.models.wan22.action_dit import ActionHead
from fastwam.models.wan22.helpers.gradient import gradient_checkpoint_forward
from fastwam.utils.logging_config import get_logger

from .wan_video_dit import DiTBlock, precompute_freqs_cis

logger = get_logger(__name__)
_ACTION_INIT_LOCK = threading.RLock()


class ActionDiT(_upstream_action_dit.ActionDiT):
    @functools.wraps(_upstream_action_dit.ActionDiT.__init__)
    def __init__(self, *args, **kwargs):
        with _ACTION_INIT_LOCK:
            orig_block = _upstream_action_dit.DiTBlock
            _upstream_action_dit.DiTBlock = DiTBlock
            try:
                super().__init__(*args, **kwargs)
            finally:
                _upstream_action_dit.DiTBlock = orig_block

    def _apply(self, fn, recurse=True):
        previous_freqs_device = self.freqs.device
        result = torch.nn.Module._apply(self, fn, recurse=recurse)
        device = self.action_encoder.weight.device
        if device != previous_freqs_device:
            # Generate RoPE directly on the destination device. Copying the CPU
            # cache here or in pre_dit would introduce an HtoD transfer.
            self.freqs = precompute_freqs_cis(
                self.attn_head_dim,
                end=1024,
                device=device,
            )
        return result

    @classmethod
    def from_pretrained(
        cls,
        action_dit_config: dict[str, Any],
        action_dit_pretrained_path: str | None = None,
        skip_dit_load_from_pretrain: bool = False,
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.bfloat16,
    ) -> "ActionDiT":
        if action_dit_config is None:
            raise ValueError("`action_dit_config` is required for ActionDiT.from_pretrained().")
        if skip_dit_load_from_pretrain:
            logger.info(
                "Skipping ActionDiT pretrained load (`skip_dit_load_from_pretrain=True`); "
                "initializing action expert randomly and expecting checkpoint override."
            )
            return cls(**action_dit_config).to(device=device, dtype=torch_dtype)
        if not action_dit_pretrained_path:
            logger.info("No `action_dit_pretrained_path` provided, initializing ActionDiT with random weights.")
            return cls(**action_dit_config).to(device=device, dtype=torch_dtype)

        p = Path(action_dit_pretrained_path).expanduser()
        if not p.is_absolute():
            candidates = []
            try:
                # Hydra may change the process cwd to its run directory. Its
                # resolver keeps paths relative to the original launch cwd.
                from hydra.utils import to_absolute_path

                candidates.append(Path(to_absolute_path(str(p))))
            except (ImportError, ValueError):
                pass

            candidates.append(Path.cwd() / p)

            # Keep source-checkout compatibility, but do not treat an installed
            # package's Python prefix as the project root.
            import fastwam

            source_root = Path(fastwam.__file__).resolve().parents[2]
            if (source_root / "pyproject.toml").is_file():
                candidates.append(source_root / p)

            p = next((candidate for candidate in candidates if candidate.is_file()), candidates[0])
        p = p.resolve()
        action_dit_pretrained_path = str(p)
        if not p.is_file():
            raise FileNotFoundError(
                f"`action_dit_pretrained_path` does not exist: {action_dit_pretrained_path}"
            )

        action_cfg = dict(action_dit_config)
        action_expert = cls(**action_cfg).to(device=device, dtype=torch_dtype)
        action_state = action_expert.state_dict()
        expected_backbone_keys = cls.backbone_key_set(action_state.keys())

        payload = torch.load(action_dit_pretrained_path, map_location="cpu", weights_only=True)
        if not isinstance(payload, dict):
            raise ValueError(
                f"Invalid action backbone payload type from {action_dit_pretrained_path}: {type(payload)}"
            )

        policy = payload.get("policy", {})
        if policy:
            logger.info(f"ActionDiT backbone payload policy: {policy}")

        meta = payload.get("meta")
        if not isinstance(meta, dict):
            raise ValueError(
                f"`meta` must be a dict in {action_dit_pretrained_path}, got {type(meta)}"
            )
        expected_meta = {
            "hidden_dim": int(action_cfg["hidden_dim"]),
            "ffn_dim": int(action_cfg["ffn_dim"]),
            "num_layers": int(action_cfg["num_layers"]),
            "num_heads": int(action_cfg["num_heads"]),
            "attn_head_dim": int(action_cfg["attn_head_dim"]),
            "text_dim": int(action_cfg["text_dim"]),
            "freq_dim": int(action_cfg["freq_dim"]),
            "eps": float(action_cfg["eps"]),
        }
        for key in cls.ACTION_BACKBONE_META_KEYS:
            if key not in meta:
                raise ValueError(f"`meta.{key}` missing in {action_dit_pretrained_path}")
            expected_value = expected_meta[key]
            got_value = meta[key]
            if key == "eps":
                if abs(float(got_value) - float(expected_value)) > 1e-12:
                    raise ValueError(
                        f"`meta.{key}` mismatch in {action_dit_pretrained_path}: "
                        f"expected {expected_value}, got {got_value}"
                    )
            elif int(got_value) != int(expected_value):
                raise ValueError(
                    f"`meta.{key}` mismatch in {action_dit_pretrained_path}: "
                    f"expected {expected_value}, got {got_value}"
                )

        backbone_state_dict = payload.get("backbone_state_dict")
        if not isinstance(backbone_state_dict, dict):
            raise ValueError(
                f"`backbone_state_dict` must be a dict in {action_dit_pretrained_path}, "
                f"got {type(backbone_state_dict)}"
            )

        provided_keys = set(backbone_state_dict.keys())
        missing_keys = sorted(expected_backbone_keys - provided_keys)
        unexpected_keys = sorted(provided_keys - expected_backbone_keys)
        if missing_keys or unexpected_keys:
            raise ValueError(
                "Action backbone key mismatch in preprocessed payload. "
                f"missing={missing_keys[:10]}{'...' if len(missing_keys) > 10 else ''}, "
                f"unexpected={unexpected_keys[:10]}{'...' if len(unexpected_keys) > 10 else ''}"
            )

        merged_state = dict(action_state)
        for key in expected_backbone_keys:
            value = backbone_state_dict[key]
            if not isinstance(value, torch.Tensor):
                raise ValueError(
                    f"`backbone_state_dict[{key}]` must be torch.Tensor in {action_dit_pretrained_path}, "
                    f"got {type(value)}"
                )
            target = merged_state[key]
            if tuple(value.shape) != tuple(target.shape):
                raise ValueError(
                    f"Shape mismatch for `{key}` in {action_dit_pretrained_path}: "
                    f"expected {tuple(target.shape)}, got {tuple(value.shape)}"
                )
            merged_state[key] = value.to(device=target.device, dtype=target.dtype)

        action_expert.load_state_dict(merged_state, strict=True)
        logger.info(
            f"Loaded ActionDiT backbone from {action_dit_pretrained_path} "
            f"({len(expected_backbone_keys)} tensors loaded; action_encoder/head kept random)."
        )
        return action_expert

    def forward(
        self,
        action_tokens: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor,
        context_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        pre_state = self.pre_dit(
            action_tokens=action_tokens,
            timestep=timestep,
            context=context,
            context_mask=context_mask,
        )
        x = pre_state["tokens"]
        context = pre_state["context"]
        t_mod = pre_state["t_mod"]
        freqs = pre_state["freqs"]
        context_mask = pre_state["context_mask"]

        for block in self.blocks:
            if self.use_gradient_checkpointing:
                x = gradient_checkpoint_forward(
                    block,
                    self.use_gradient_checkpointing,
                    x,
                    context,
                    t_mod,
                    freqs,
                    context_mask=context_mask,
                    self_attn_mask=None,
                )
            else:
                x = block(
                    x,
                    context,
                    t_mod,
                    freqs,
                    context_mask=context_mask,
                    self_attn_mask=None,
                )

        return self.post_dit(x, pre_state)
