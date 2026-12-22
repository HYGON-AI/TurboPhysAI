# Copyright (c) 2026 The FastWAM Authors
# SPDX-License-Identifier: MIT
# Adapted for TurboPhysAI: package imports, lazy compilation and legacy API compatibility.
# See third_party/licenses/FastWAM-MIT.txt and THIRD_PARTY_NOTICES.md.

import functools
import threading
from typing import Optional

import torch
import torch.nn.functional as F
from einops import rearrange
from fastwam.models.wan22 import wan_video_dit as _upstream_dit
from fastwam.models.wan22.helpers.gradient import gradient_checkpoint_forward
from fastwam.models.wan22.wan_video_dit import (
    GateModule,
    Head,
    MLP,
    RMSNorm,
    create_group_causal_attn_mask,
    modulate,
    sinusoidal_embedding_1d,
)
from fastwam.utils.logging_config import get_logger

try:
    from .softmax_ops import attention_with_softmax
except ModuleNotFoundError as exc:
    if exc.name != "triton":
        raise
    attention_with_softmax = F.scaled_dot_product_attention

logger = get_logger(__name__)
_DIT_INIT_LOCK = threading.RLock()


def flash_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    num_heads: int,
    ctx_mask: Optional[torch.Tensor] = None,
    compatibility_mode=True,
):
    if compatibility_mode:
        q = rearrange(q, "b s (n d) -> b n s d", n=num_heads)
        k = rearrange(k, "b s (n d) -> b n s d", n=num_heads)
        v = rearrange(v, "b s (n d) -> b n s d", n=num_heads)
        x = attention_with_softmax(q, k, v, ctx_mask)
        x = rearrange(x, "b n s d -> b s (n d)", n=num_heads)
        return x
    raise NotImplementedError(
        "Only compatibility mode is implemented for flash attention. Please set compatibility_mode=True."
    )


def precompute_freqs_cis_3d(
    dim: int,
    end: int = 1024,
    theta: float = 10000.0,
    device=None,
):
    f_freqs_cis = precompute_freqs_cis(dim - 2 * (dim // 3), end, theta, device)
    h_freqs_cis = precompute_freqs_cis(dim // 3, end, theta, device)
    w_freqs_cis = precompute_freqs_cis(dim // 3, end, theta, device)
    return f_freqs_cis, h_freqs_cis, w_freqs_cis


def precompute_freqs_cis(
    dim: int,
    end: int = 1024,
    theta: float = 10000.0,
    device=None,
):
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, device=device)[: (dim // 2)].double() / dim))
    freqs = torch.outer(torch.arange(end, device=freqs.device), freqs)
    return torch.polar(torch.ones_like(freqs), freqs)


def rope_apply(x, freqs, num_heads):
    x = rearrange(x, "b s (n d) -> b s n d", n=num_heads)
    x_out = torch.view_as_complex(x.to(torch.float64).reshape(x.shape[0], x.shape[1], x.shape[2], -1, 2))
    freqs = freqs.to(torch.complex64) if freqs.device.type == "npu" else freqs
    x_out = torch.view_as_real(x_out * freqs).flatten(2)
    return x_out.to(x.dtype)


class AttentionModule(_upstream_dit.AttentionModule):
    def forward(self, q, k, v, ctx_mask=None):
        return flash_attention(q=q, k=k, v=v, num_heads=self.num_heads, ctx_mask=ctx_mask)


class SelfAttention(_upstream_dit.SelfAttention):
    def forward(self, x, freqs, self_attn_mask: Optional[torch.Tensor] = None):
        q = self.norm_q(self.q(x))
        k = self.norm_k(self.k(x))
        v = self.v(x)
        q = rope_apply(q, freqs, self.num_heads)
        k = rope_apply(k, freqs, self.num_heads)
        x = flash_attention(q=q, k=k, v=v, num_heads=self.num_heads, ctx_mask=self_attn_mask)
        return self.o(x)


class CrossAttention(_upstream_dit.CrossAttention):
    def forward(self, x: torch.Tensor, ctx: torch.Tensor, ctx_mask: Optional[torch.Tensor] = None):
        q = self.norm_q(self.q(x))
        k = self.norm_k(self.k(ctx))
        v = self.v(ctx)
        x = flash_attention(q=q, k=k, v=v, num_heads=self.num_heads, ctx_mask=ctx_mask)
        return self.o(x)


class DiTBlock(_upstream_dit.DiTBlock):
    @functools.wraps(_upstream_dit.DiTBlock.__init__)
    def __init__(self, *args, **kwargs):
        with _DIT_INIT_LOCK:
            orig_sa = _upstream_dit.SelfAttention
            orig_ca = _upstream_dit.CrossAttention
            _upstream_dit.SelfAttention = SelfAttention
            _upstream_dit.CrossAttention = CrossAttention
            try:
                super().__init__(*args, **kwargs)
            finally:
                _upstream_dit.SelfAttention = orig_sa
                _upstream_dit.CrossAttention = orig_ca


class WanVideoDiT(_upstream_dit.WanVideoDiT):
    @functools.wraps(_upstream_dit.WanVideoDiT.__init__)
    def __init__(self, *args, **kwargs):
        with _DIT_INIT_LOCK:
            orig_block = _upstream_dit.DiTBlock
            _upstream_dit.DiTBlock = DiTBlock
            try:
                super().__init__(*args, **kwargs)
            finally:
                _upstream_dit.DiTBlock = orig_block

    def _apply(self, fn, recurse=True):
        previous_freqs_device = self.freqs[0].device
        result = torch.nn.Module._apply(self, fn, recurse=recurse)
        device = self.patch_embedding.weight.device
        if device != previous_freqs_device:
            # Generate RoPE directly on the destination device instead of
            # copying the precomputed CPU table (HtoD). This also preserves the
            # complex dtype when the model is cast to bf16/fp16.
            self.freqs = precompute_freqs_cis_3d(
                self.attn_head_dim,
                device=device,
            )
        return result

    def _validate_forward_inputs(
        self,
        x: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor,
        context_mask: Optional[torch.Tensor],
        action: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if x.ndim == 5 and context.ndim == 3 and timestep.ndim == 1:
            if self.action_conditioned and not (x.shape[2] == 1 and action is None) and action is None:
                raise ValueError("Action input is required for action-conditioned model.")
            if timestep.shape[0] == 1 and x.shape[0] > 1 and x.shape[0] == context.shape[0] and self.training:
                raise ValueError("During training, timestep length must match batch_size.")
        return super()._validate_forward_inputs(x, timestep, context, context_mask, action)

    def forward(
        self,
        x: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor,
        context_mask: Optional[torch.Tensor] = None,
        action: Optional[torch.Tensor] = None,
        fuse_vae_embedding_in_latents: bool = False,
        control_camera_latents_input: Optional[torch.Tensor] = None,
    ):
        pre_state = self.pre_dit(
            x=x,
            timestep=timestep,
            context=context,
            context_mask=context_mask,
            action=action,
            fuse_vae_embedding_in_latents=fuse_vae_embedding_in_latents,
            control_camera_latents_input=control_camera_latents_input,
        )
        x_tokens = pre_state["tokens"]
        context_emb = pre_state["context"]
        t_mod = pre_state["t_mod"]
        freqs = pre_state["freqs"]
        context_attn_mask = pre_state["context_mask"]
        self_attn_mask = self.build_video_to_video_mask(
            video_seq_len=x_tokens.shape[1],
            video_tokens_per_frame=int(pre_state["meta"]["tokens_per_frame"]),
            device=x_tokens.device,
        )

        for block in self.blocks:
            if self.use_gradient_checkpointing:
                x_tokens = gradient_checkpoint_forward(
                    block,
                    self.use_gradient_checkpointing,
                    x_tokens,
                    context_emb,
                    t_mod,
                    freqs,
                    context_mask=context_attn_mask,
                    self_attn_mask=self_attn_mask,
                )
            else:
                x_tokens = block(
                    x_tokens,
                    context_emb,
                    t_mod,
                    freqs,
                    context_mask=context_attn_mask,
                    self_attn_mask=self_attn_mask,
                )

        return self.post_dit(x_tokens, pre_state)
