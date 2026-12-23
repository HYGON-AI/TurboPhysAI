"""Compile Qwen3-VL vision blocks for fixed image layouts."""

from functools import wraps

import torch
from transformers.modeling_flash_attention_utils import lazy_import_flash_attention
from transformers.models.qwen3_vl import modeling_qwen3_vl as qwen

from . import torch_compile_disabled


def wrap_visual(original, options):
    if torch_compile_disabled():
        return original

    @wraps(original)
    def forward(self, hidden_states, grid_thw, **kwargs):
        # Only Spirit's HCU training wrapper supplies a validated CPU layout.
        cache = getattr(self, "_spirit_position_cache", None)
        layout = cache.uniform_layout if cache is not None else None
        if (
            self.training and layout is not None
            and self.config._attn_implementation == "flash_attention_2"
            and len(grid_thw) == layout[0]
            and layout == getattr(self, "_spirit_compile_layout", layout)
        ):
            count, height, width = layout
            length = height * width
            if hidden_states.shape[0] == count * length:
                # FA2 backward needs separate Q and K offsets. Transformers builds Q.
                cu_k = getattr(self, "_spirit_cu_k", None)
                if cu_k is None or cu_k.device != grid_thw.device:
                    cu_k = torch.arange(count + 1, dtype=torch.int32, device=grid_thw.device) * length
                    self._spirit_cu_k = cu_k
                    self._spirit_compile_layout = layout
                # Checkpoint replay runs after the position-cache context exits.
                kwargs.update(vision_max_seqlen=length, vision_cu_k=cu_k)
        return original(self, hidden_states, grid_thw, **kwargs)

    return forward


def wrap_block(original, options):
    if torch_compile_disabled():
        return original

    # Share the unbound forward across blocks. Keep HF checkpointing outside Dynamo.
    compiled = None

    @wraps(original)
    def forward(self, *args, **kwargs):
        nonlocal compiled
        if "vision_max_seqlen" not in kwargs:
            return original(self, *args, **kwargs)
        if compiled is None:
            lazy_import_flash_attention("flash_attention_2")
            compiled = torch.compile(
                original, backend="inductor", fullgraph=True, dynamic=False,
                options={"emulate_precision_casts": True},
            )
        return compiled(self, *args, **kwargs)

    return forward


def wrap_attention(original, options):
    if torch_compile_disabled():
        return original

    @wraps(original)
    def forward(
        self, hidden_states, cu_seqlens, rotary_pos_emb=None, position_embeddings=None,
        *, vision_max_seqlen=None, vision_cu_k=None, **kwargs,
    ):
        if vision_max_seqlen is None:
            return original(self, hidden_states, cu_seqlens, rotary_pos_emb, position_embeddings, **kwargs)

        seq_len = hidden_states.shape[0]
        q, k, v = self.qkv(hidden_states).reshape(seq_len, 3, self.num_heads, -1).unbind(1)
        # Resolve RoPE at call time so Spirit's packed training can install Liger.
        q, k = qwen.apply_rotary_pos_emb_vision(q, k, *position_embeddings)
        attention = qwen.ALL_ATTENTION_FUNCTIONS["flash_attention_2"]
        output, _ = attention(
            self,
            q.transpose(0, 1).unsqueeze(0),
            k.transpose(0, 1).unsqueeze(0),
            v.transpose(0, 1).unsqueeze(0),
            attention_mask=None,
            scaling=self.scaling,
            dropout=self.attention_dropout if self.training else 0.0,
            cu_seq_lens_q=cu_seqlens,
            cu_seq_lens_k=vision_cu_k,
            max_length_q=vision_max_seqlen,
            max_length_k=vision_max_seqlen,
            is_causal=False,
            **kwargs,
        )
        return self.proj(output.reshape(seq_len, -1).contiguous())

    return forward
