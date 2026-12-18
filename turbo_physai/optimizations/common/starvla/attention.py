# Copyright 2026 Hygon Information Technology Co., Ltd.
# Copyright 2025 starVLA community. All rights reserved.
# SPDX-License-Identifier: MIT
# Adapted from starVLA/model/modules/vlm/QWen3.py at
# starVLA/starVLA c00b8e18c1b5ba6228fd68a8f38acca8df4e938a.
# Modified by Hygon. See third_party/licenses/StarVLA-MIT.txt and THIRD_PARTY_NOTICES.md.
"""Qwen3 constructor replacement: Group selection explicitly requires FA2."""


def fa2_init(self, config=None, **kwargs):
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    from starVLA.model.modules.vlm.QWen3 import _ACTION_TOKEN_MIN, _ACTION_TOKEN_MAX

    torch.nn.Module.__init__(self)
    model_id = config.framework.get("qwenvl", {}).get("base_vlm", "Qwen/Qwen3-VL-4B-Instruct")
    self.model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_id, attn_implementation="flash_attention_2", dtype=torch.bfloat16,
        ignore_mismatched_sizes=True,
    )
    self.processor = AutoProcessor.from_pretrained(model_id)
    self.processor.tokenizer.padding_side = "left"
    self.config = config
    self.model.config.hidden_size = self.model.config.text_config.hidden_size
    if "-Action" in model_id:
        self._ACTION_TOKEN_MIN = _ACTION_TOKEN_MIN
        self._ACTION_TOKEN_MAX = _ACTION_TOKEN_MAX
