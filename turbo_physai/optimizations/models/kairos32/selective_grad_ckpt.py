# Adapted from kairos-agi/kairos32, commit 76533f053ffa0d284df6c231f618b607c5f3b3ab
# (kairos/pipelines/diffsynth/_impl/models/multi_dit_wrapper.py).
# Copyright 2026 Hygon Information Technology Co., Ltd.
# Modified by Hygon.
# SPDX-License-Identifier: Apache-2.0

"""Selective per-layer gradient checkpointing for Kairos MoT DiT blocks."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
import functools
import os
from typing import Any


def _resolve_ckpt_layers(options: Mapping[str, Any], num_layers: int) -> int:
    env_val = os.environ.get("KAIROS_GRAD_CKPT_LAYERS", "").strip()
    if env_val:
        return int(env_val)
    opt_val = options.get("grad_ckpt_layers")
    if opt_val is not None:
        return int(opt_val)
    return num_layers


def mot_dit_blocks_forward_wrapper(original: Any, options: Mapping[str, Any]):
    if os.getenv("TURBO_PHYSAI_DISABLE_TORCH_COMPILE", "0") == "1":
        return original
    forward_one_layer = original.__globals__["forward_one_layer"]
    inner = original.__globals__.get("_forward_one_layer")
    compiled = {}

    @functools.wraps(original)
    def wrapped(
        dit_d,
        attention_mask_d,
        embed_d,
        freqs_d,
        context_d,
        t_mod_d,
        video_seq_len,
        input_kv_cache=None,
        return_kv_cache=False,
        use_gradient_checkpointing=False,
        use_gradient_checkpointing_offload=False,
        gradient_checkpointing_level="block",
        action_domain=None,
    ):
        if input_kv_cache is None:
            input_kv_cache = {}

        assert "video" in dit_d or "action" in dit_d
        if len(input_kv_cache) > 0:
            assert len(input_kv_cache) == 1
            cache_name = next(iter(input_kv_cache.keys()))
            if cache_name == "video":
                assert "video" not in dit_d
                assert "action" in dit_d and len(dit_d) == 1
            elif cache_name == "action":
                assert "action" not in dit_d
                assert "video" in dit_d and len(dit_d) == 1
            else:
                raise ValueError(f"Unsupported input_kv_cache key: {cache_name}")
            assert return_kv_cache is False
        if return_kv_cache:
            assert len(input_kv_cache) == 0

        available_dits = ["video"] if "video" in dit_d else []
        for key in dit_d:
            if key not in available_dits:
                available_dits.append(key)

        attn_methods = [dit_d[key].attn_method for key in dit_d]
        assert len(set(attn_methods)) == 1, "all dit should have the same attn_methods"
        attn_method = attn_methods[0]

        num_layers_list = [dit.num_layers for dit in dit_d.values()]
        assert (
            len(set(num_layers_list)) == 1
        ), "all dit should have the same number of layers"
        num_layers = num_layers_list[0]

        tokens_all = dict(embed_d)
        kv_cache = defaultdict(list)
        ckpt_layers = _resolve_ckpt_layers(options, num_layers)

        compile_blocks = (
            inner is not None
            and not input_kv_cache
            and not return_kv_cache
            and os.getenv("KAIROS_COMPILE_DIT_BLOCKS", "0") == "1"
        )
        if compile_blocks:
            import torch

            mode = os.getenv("KAIROS_DIT_COMPILE_MODE", "default")
            freqs_d = {
                k: torch.view_as_real(v.contiguous())
                if isinstance(v, torch.Tensor) and v.is_complex()
                else v
                for k, v in freqs_d.items()
            }
            t_mod_d = {
                k: v.expand(embed_d[k].shape[0], -1, -1, -1).contiguous()
                if (
                    isinstance(v, torch.Tensor)
                    and v.ndim == 4
                    and v.shape[0] == 1
                    and k in embed_d
                    and embed_d[k].shape[0] > 1
                )
                else v
                for k, v in t_mod_d.items()
            }

        for layer_idx in range(num_layers):
            layer_use_ckpt = bool(use_gradient_checkpointing) and (
                layer_idx < ckpt_layers
            )
            fn = forward_one_layer
            extra = {"gradient_checkpointing_level": gradient_checkpointing_level}
            if compile_blocks and not layer_use_ckpt:
                key = (mode, layer_idx)
                if key not in compiled:
                    compiled[key] = torch.compile(inner, dynamic=False, mode=mode)
                fn = compiled[key]
                extra = {}
            tokens_all, kv_cache = fn(
                layer_idx=layer_idx,
                dit_d=dit_d,
                available_dits=available_dits,
                tokens_all=tokens_all,
                freqs_d=freqs_d,
                t_mod_d=t_mod_d,
                attention_mask_d=attention_mask_d,
                context_d=context_d,
                embed_d=embed_d,
                video_seq_len=video_seq_len,
                input_kv_cache=input_kv_cache,
                return_kv_cache=return_kv_cache,
                kv_cache=kv_cache,
                use_gradient_checkpointing=layer_use_ckpt,
                use_gradient_checkpointing_offload=(
                    bool(use_gradient_checkpointing_offload) and layer_use_ckpt
                ),
                **extra,
                attn_method=attn_method,
                action_domain=action_domain,
            )

        if return_kv_cache:
            for key in kv_cache:
                assert len(kv_cache[key]) == num_layers
            tokens_all["kv_cache"] = kv_cache

        return tokens_all

    return wrapped
