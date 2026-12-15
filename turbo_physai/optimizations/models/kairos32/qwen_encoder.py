# Adapted from kairos-agi/kairos32, commit 76533f053ffa0d284df6c231f618b607c5f3b3ab
# (kairos/pipelines/diffsynth/_impl/models/wan_video_text_encoder_qwen3_5.py).
# Copyright 2026 Hygon Information Technology Co., Ltd.
# Modified by Hygon.
# SPDX-License-Identifier: Apache-2.0

"""Batched image+text encoding and optional lossless cache for Qwen3.5 VLM."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping
import functools
import hashlib
import os
from typing import Any, List, Optional, Union


def _ensure_encoder_cache_attrs(encoder: Any) -> None:
    if not hasattr(encoder, "_cached_device_dtype"):
        encoder._cached_device_dtype = None
    if not hasattr(encoder, "_vlm_prompt_cache"):
        encoder._vlm_prompt_cache = OrderedDict()
    if not hasattr(encoder, "_vlm_cache_enabled"):
        encoder._vlm_cache_enabled = (
            int(os.environ.get("KAIROS_VLM_PROMPT_CACHE", "0")) == 1
        )
    if not hasattr(encoder, "_vlm_cache_max"):
        encoder._vlm_cache_max = int(
            os.environ.get("KAIROS_VLM_PROMPT_CACHE_MAX", "2048")
        )


def qwen_text_encoder_init_wrapper(original: Any, options: Mapping[str, Any]):
    del options

    @functools.wraps(original)
    def wrapped(self, *args: Any, **kwargs: Any):
        result = original(self, *args, **kwargs)
        _ensure_encoder_cache_attrs(self)
        return result

    return wrapped


def _output_length(length: int, batch: int) -> int:
    if length and batch > 1 and os.getenv("KAIROS_VLM_STATIC_BUCKETS", "0") == "1":
        return next(
            (n for n in (64, 128, 192, 256, 384, 512, 1024) if n >= length), length
        )
    return length


def get_qwen_prompt_embeds_batched(
    self,
    prompt: Union[str, List[str]],
    images: Optional[Union[Any, List[Any]]] = None,
    device: Optional[Any] = None,
    dtype: Optional[Any] = None,
):
    import numpy as np
    import torch

    _ensure_encoder_cache_attrs(self)

    device = device or torch.device("cuda")
    dtype = dtype or self.text_encoder.dtype
    if self._cached_device_dtype != (device, dtype):
        self.text_encoder.to(device=device, dtype=dtype)
        self._cached_device_dtype = (device, dtype)

    if isinstance(prompt, str):
        prompt_list = [prompt]
    else:
        prompt_list = prompt
    bsz = len(prompt_list)

    if images is None:
        images_list = [None] * bsz
    else:
        if isinstance(images, list):
            images_list = images
        else:
            images_list = [images]
        if len(images_list) != bsz:
            raise ValueError(
                f"len(images)={len(images_list)} must match len(prompt)={bsz}"
            )

    cache_keys = None
    if self._vlm_cache_enabled:
        cache_keys = []
        cached_hits = []
        for p, img in zip(prompt_list, images_list):
            p_norm = " " if (p is None or not str(p).strip()) else str(p)
            if img is None:
                img_sig = None
            elif isinstance(img, torch.Tensor):
                arr = img.detach().cpu().numpy()
                img_sig = (
                    "tensor",
                    tuple(img.shape),
                    str(img.dtype),
                    hashlib.blake2b(arr.tobytes(), digest_size=16).hexdigest(),
                )
            else:
                arr = np.asarray(img)
                img_sig = (
                    "array",
                    tuple(arr.shape),
                    str(arr.dtype),
                    getattr(img, "mode", None),
                    hashlib.blake2b(arr.tobytes(), digest_size=16).hexdigest(),
                )
            key = (p_norm, img_sig, str(dtype))
            cache_keys.append(key)
            if key in self._vlm_prompt_cache:
                self._vlm_prompt_cache.move_to_end(key)
                cached_hits.append(self._vlm_prompt_cache[key])
            else:
                cached_hits.append(None)
        if all(h is not None for h in cached_hits):
            max_l = max(h.shape[0] for h in cached_hits) if bsz > 0 else 0
            max_l = _output_length(max_l, bsz)
            hidden_dim = (
                cached_hits[0].shape[-1]
                if max_l > 0
                else self.text_encoder.config.hidden_size
            )
            if max_l == 0:
                return (
                    torch.zeros((bsz, 1, hidden_dim), device=device, dtype=dtype),
                    torch.zeros((bsz, 1), device=device, dtype=torch.bool),
                )
            prompt_embeds = torch.zeros(
                (bsz, max_l, hidden_dim), device=device, dtype=dtype
            )
            encoder_attention_mask = torch.zeros(
                (bsz, max_l), device=device, dtype=torch.bool
            )
            for idx, h_cpu in enumerate(cached_hits):
                length = h_cpu.shape[0]
                prompt_embeds[idx, :length] = h_cpu.to(
                    device=device, dtype=dtype, non_blocking=True
                )
                encoder_attention_mask[idx, :length] = True
            return prompt_embeds, encoder_attention_mask

    has_image = [img is not None for img in images_list]
    if any(has_image) and not all(has_image):
        prompt_h_list = []
        prompt_m_list = []
        for p, img in zip(prompt_list, images_list):
            h, m = self._encode_single_qwen_prompt(p, img, device, dtype)
            prompt_h_list.append(h)
            prompt_m_list.append(m)
        max_l = max(h.shape[0] for h in prompt_h_list) if bsz > 0 else 0
        if max_l == 0:
            hidden_dim = self.text_encoder.config.hidden_size
            prompt_embeds = torch.zeros(
                (bsz, 1, hidden_dim), device=device, dtype=dtype
            )
            encoder_attention_mask = torch.zeros(
                (bsz, 1), device=device, dtype=torch.bool
            )
            return prompt_embeds, encoder_attention_mask
        max_l = _output_length(max_l, bsz)
        hidden_dim = prompt_h_list[0].shape[-1]
        prompt_embeds = torch.zeros(
            (bsz, max_l, hidden_dim), device=device, dtype=dtype
        )
        encoder_attention_mask = torch.zeros(
            (bsz, max_l), device=device, dtype=torch.bool
        )
        for idx, (h, m) in enumerate(zip(prompt_h_list, prompt_m_list)):
            length = h.shape[0]
            prompt_embeds[idx, :length] = h
            encoder_attention_mask[idx, :length] = m
        if cache_keys is not None:
            for key, h in zip(cache_keys, prompt_h_list):
                self._vlm_prompt_cache[key] = h.detach().to(device="cpu", dtype=dtype)
                if len(self._vlm_prompt_cache) > self._vlm_cache_max:
                    self._vlm_prompt_cache.popitem(last=False)
        return prompt_embeds.to(dtype=dtype), encoder_attention_mask

    chat_texts = []
    for p, img in zip(prompt_list, images_list):
        if p is None or not str(p).strip():
            p = " "
        if img is not None:
            user_content = [
                {"type": "image"},
                {"type": "text", "text": p},
            ]
        else:
            user_content = [
                {"type": "text", "text": p},
            ]

        if self.kairos_rm_sys_prompt_in_vlm:
            messages = [{"role": "user", "content": user_content}]
        else:
            messages = [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": user_content},
            ]

        chat_texts.append(self._apply_chat_template(messages))

    batch_images = images_list if all(has_image) else None
    max_pixels = getattr(self, "max_pixels", 448 * 448)
    model_inputs = self.processor(
        text=chat_texts,
        images=batch_images,
        padding=True,
        truncation=True,
        max_length=self.tokenizer_max_length,
        return_tensors="pt",
        images_kwargs={"max_pixels": max_pixels, "do_resize": True},
    )
    mask = model_inputs.get("attention_mask")
    valid_lens = (
        mask.sum(dim=1).tolist()
        if mask is not None
        else [model_inputs["input_ids"].shape[1]] * bsz
    )
    model_inputs = {
        k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v
        for k, v in model_inputs.items()
    }

    backbone = getattr(self.text_encoder, "model", None)
    if backbone is not None and os.getenv("KAIROS_VLM_SKIP_LM_HEAD", "1") == "1":
        hidden_states = backbone(
            **model_inputs, use_cache=False, output_hidden_states=False
        ).last_hidden_state
    else:
        hidden_states = self.text_encoder(
            **model_inputs, output_hidden_states=True
        ).hidden_states[-1]
    start = self.prompt_template_encode_start_idx
    lengths = [max(0, int(v) - start) for v in valid_lens]
    max_l = _output_length(max(lengths, default=0), bsz)
    if max_l == 0:
        hidden_dim = hidden_states.shape[-1]
        prompt_embeds = hidden_states.new_zeros((bsz, 1, hidden_dim))
        encoder_attention_mask = torch.zeros((bsz, 1), device=device, dtype=torch.bool)
        return prompt_embeds.to(dtype=dtype), encoder_attention_mask

    hidden_dim = hidden_states.shape[-1]
    prompt_embeds = hidden_states.new_zeros((bsz, max_l, hidden_dim), dtype=dtype)
    encoder_attention_mask = torch.zeros((bsz, max_l), device=device, dtype=torch.bool)
    for idx, (valid_len, length) in enumerate(zip(valid_lens, lengths)):
        if length > 0:
            h = hidden_states[idx, start : int(valid_len), :]
            prompt_embeds[idx, :length] = h
            encoder_attention_mask[idx, :length] = True
            if cache_keys is not None:
                self._vlm_prompt_cache[cache_keys[idx]] = h.detach().to(
                    device="cpu", dtype=dtype
                )
                if len(self._vlm_prompt_cache) > self._vlm_cache_max:
                    self._vlm_prompt_cache.popitem(last=False)

    return prompt_embeds, encoder_attention_mask
