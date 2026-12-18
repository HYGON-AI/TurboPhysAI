# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
# Original model code: Copyright 2025 starVLA community, MIT License.
from __future__ import annotations

from typing import List

from turbo_physai.optimizations.common.starvla.prefetch import train_with_prefetch


def groot_forward(
    self,
    examples: List[dict] = None,
    **kwargs,
) -> dict:
    import numpy as np
    import torch

    actions = [example["action"] for example in examples]
    state = [example["state"] for example in examples] if "state" in examples[0] else None
    qwen_inputs = kwargs.get("prepared_qwen_inputs")
    if qwen_inputs is None:
        qwen_inputs = prepare_groot(self, examples)
    qwen_inputs = qwen_inputs.to(self.qwen_vl_interface.model.device)
    backbone_attention_mask = qwen_inputs.get("attention_mask", None)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        qwenvl_outputs = self.qwen_vl_interface(
            **qwen_inputs,
            output_attentions=False,
            output_hidden_states=True,
            return_dict=True,
        )
        # last_hidden_state: [B, seq_len, H]
        last_hidden = qwenvl_outputs.hidden_states[-1]  # [B, L, H]

    with torch.autocast("cuda", dtype=torch.float32):
        actions = torch.tensor(
            np.array(actions), device=last_hidden.device, dtype=last_hidden.dtype
        )  # [B, T_full, action_dim]
        actions_target = actions[:, -self.action_horizon :, :]  # (B, action_horizon, action_dim)

        repeated_diffusion_steps = (
            self.config.framework.action_model.get("repeated_diffusion_steps", 4)
            if self.config and hasattr(self.config, "framework")
            else 4
        )
        actions_target_repeated = actions_target.repeat(repeated_diffusion_steps, 1, 1)
        last_hidden_repeated = last_hidden.repeat(repeated_diffusion_steps, 1, 1)
        if backbone_attention_mask is not None:
            backbone_attention_mask = backbone_attention_mask.repeat(repeated_diffusion_steps, 1).to(
                dtype=torch.bool
            )

        state_repeated = None
        if state is not None:
            state = torch.tensor(np.array(state), device=last_hidden.device, dtype=last_hidden.dtype)
            state_repeated = state.repeat(repeated_diffusion_steps, 1, 1)

        action_loss = self.action_model(
            last_hidden_repeated, actions_target_repeated, state_repeated,
            encoder_attention_mask=backbone_attention_mask,
        )  # (B, chunk_len, action_dim)

    return {"action_loss": action_loss}


def prepare_groot(self, examples: List[dict]):
    batch_images = [example["image"] for example in examples]
    instructions = [example["lang"] for example in examples]
    return self.qwen_vl_interface.build_qwenvl_inputs(
        images=batch_images,
        instructions=instructions,
        move_to_device=False,
    )


def train(self):
    return train_with_prefetch(self, "QwenGR00T", prepare_groot)
