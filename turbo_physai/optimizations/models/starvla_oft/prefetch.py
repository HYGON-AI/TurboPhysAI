# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
# Original model code: Copyright 2025 starVLA community, MIT License.
from __future__ import annotations

from typing import List

from turbo_physai.optimizations.common.starvla.prefetch import train_with_prefetch


def oft_forward(
    self,
    examples: List[dict] = None,
    **kwargs,
) -> dict:
    import numpy as np
    import torch

    actions = [example["action"] for example in examples]
    qwen_inputs = kwargs.get("prepared_qwen_inputs")
    if qwen_inputs is None:
        qwen_inputs = prepare_oft(self, examples)
    qwen_inputs = qwen_inputs.to(self.qwen_vl_interface.model.device)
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
        # Extract action token embeddings as action prediction queries
        input_ids = qwen_inputs.get("input_ids", None)
        action_queries = self._gather_action_token_embeddings(
            last_hidden, input_ids, action_token_id=self.action_token_id
        )  # [B, chunk_len, H]
        pred_actions = self.action_model.predict_action(action_queries)  # (B, chunk_len, action_dim)

        # Label alignment: take the last chunk_len segment
        actions = torch.tensor(
            np.array(actions), device=pred_actions.device, dtype=pred_actions.dtype
        )  # [B, T_full, action_dim]
        actions_target = actions[:, -self.action_horizon :, :]  # (B, action_horizon, action_dim)

        # Compute L1 loss
        action_loss = self.l1_loss(pred_actions, actions_target)

    return {"action_loss": action_loss}


def prepare_oft(self, examples: List[dict]):
    batch_images = [example["image"] for example in examples]
    instructions = [example["lang"] for example in examples]
    state = [example["state"] for example in examples] if "state" in examples[0] else None
    if state is not None:
        instructions = self.add_discretized_state_to_instruction(instructions, state)

    action_tokens = self.action_token * self.chunk_len
    prompt_suffix = f" Please predict the next {self.chunk_len} robot actions: <action>{action_tokens}<action>."
    instructions = [instruction + prompt_suffix for instruction in instructions]
    return self.qwen_vl_interface.build_qwenvl_inputs(
        images=batch_images,
        instructions=instructions,
        move_to_device=False,
    )


def train(self):
    return train_with_prefetch(self, "QwenOFT", prepare_oft)
