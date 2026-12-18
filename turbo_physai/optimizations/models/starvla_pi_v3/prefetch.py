# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
# Original model code: Copyright 2025 starVLA community, MIT License.
from __future__ import annotations

from typing import List

from turbo_physai.optimizations.common.starvla.prefetch import train_with_prefetch


def pi_forward(
    self,
    examples: List[dict] = None,
    **kwargs,
) -> dict:
    import numpy as np
    import torch

    actions = [example["action"] for example in examples]
    qwen_inputs = kwargs.get("prepared_qwen_inputs")
    if qwen_inputs is None:
        qwen_inputs = prepare_pi(self, examples)
    vl_embs_list, backbone_attention_mask = self._encode_vl_hidden_states(
        prepared_qwen_inputs=qwen_inputs
    )
    base_hidden = vl_embs_list[-1]

    with torch.autocast("cuda", dtype=torch.float32):
        # Align labels: keep only the last action_horizon timesteps.
        actions = torch.tensor(
            np.array(actions), device=base_hidden.device, dtype=base_hidden.dtype
        )  # [B, T_full, action_dim]
        actions_target = actions[:, -self.action_horizon :, :]  # (B, action_horizon, action_dim)

        repeated_diffusion_steps = (
            self.config.trainer.get("repeated_diffusion_steps", 16) if self.config and self.config.trainer else 4
        )

        actions_target_repeated = actions_target.repeat(repeated_diffusion_steps, 1, 1)
        # Repeat every VLM layer embedding to match the duplicated action batch.
        vl_embs_list_repeated = [h.repeat(repeated_diffusion_steps, 1, 1) for h in vl_embs_list]
        if backbone_attention_mask is not None:
            backbone_attention_mask = backbone_attention_mask.repeat(repeated_diffusion_steps, 1).to(
                dtype=torch.bool
            )

        action_loss = self.action_model(
            vl_embs_list_repeated,
            actions_target_repeated,
            None,  # State is encoded in the instruction tokens.
            encoder_attention_mask=backbone_attention_mask,
        )

    return {"action_loss": action_loss}


def prepare_pi(self, examples: List[dict]):
    batch_images = [example["image"] for example in examples]
    instructions = [example["lang"] for example in examples]
    state = [example["state"] for example in examples] if "state" in examples[0] else None
    if state is not None:
        instructions = self.add_discretized_state_to_instruction(instructions, state)
    return self.qwen_vl_interface.build_qwenvl_inputs(
        images=batch_images,
        instructions=instructions,
        move_to_device=False,
    )


def pi_encode(
    self, batch_images=None, instructions=None, prepared_qwen_inputs=None
) -> tuple:
    """Run QwenVL, project hidden states, and return (layer-wise embeddings, attention_mask) for the Action DiT."""
    import torch

    if prepared_qwen_inputs is None:
        qwen_inputs = self.qwen_vl_interface.build_qwenvl_inputs(
            images=batch_images, instructions=instructions
        )
    else:
        qwen_inputs = prepared_qwen_inputs.to(self.qwen_vl_interface.model.device)
    attention_mask = qwen_inputs.get("attention_mask", None)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        qwenvl_outputs = self.qwen_vl_interface(
            **qwen_inputs,
            output_attentions=False,
            output_hidden_states=True,
            return_dict=True,
        )
        vl_embs_list = list(qwenvl_outputs.hidden_states[-self.num_action_dit_layers:])
        vl_embs_list = self._project_vl_hidden_for_action(vl_embs_list)
    return vl_embs_list, attention_mask


def train(self):
    return train_with_prefetch(self, "QwenPI_v3", prepare_pi)
