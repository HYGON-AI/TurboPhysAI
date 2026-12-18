# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause
"""Check that the FlashAttention 2 backend is available to Qwen3-VL."""
from turbo_physai import CompatibilityResult


def flash_attention_2(_context):
    try:
        from transformers.utils import is_flash_attn_2_available

        if not is_flash_attn_2_available():
            return CompatibilityResult(False, reason="Transformers cannot use FlashAttention 2 on this device")
        # Check the same public wheel entry points that Qwen3-VL will import.
        from flash_attn import flash_attn_func, flash_attn_varlen_func
        from flash_attn.bert_padding import pad_input, unpad_input
    except (ImportError, OSError) as exc:
        return CompatibilityResult(False, reason=f"FlashAttention 2 import failed: {exc}")
    return CompatibilityResult(
        compatible=all(map(callable, (flash_attn_func, flash_attn_varlen_func, pad_input, unpad_input))),
        expected="callable FlashAttention 2 attention and padding functions",
    )
