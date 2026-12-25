# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Text RoPE using AITER's paired Q/K forward and backward kernels."""

from functools import lru_cache
from importlib.machinery import PathFinder
from importlib.util import find_spec, module_from_spec
from pathlib import Path

import torch

from . import IS_STAGE1


# Keep the AITER extension opaque to Dynamo, with the same output layouts in FakeTensor.
_lib = torch.library.Library("turbo_physai", "FRAGMENT")
_lib.define("alpamayo2_qk_rope(Tensor q, Tensor k, Tensor cos, Tensor sin, bool bwd) -> (Tensor, Tensor)")


@lru_cache(maxsize=2)
def _rope_kernel(bwd):
    # Load the wheel's prebuilt kernels without importing AITER's global op registry.
    package = find_spec("aiter")
    if package is None:
        raise ImportError("Stage 2 fused RoPE requires AITER")
    direction = "bwd" if bwd else "fwd"
    name = f"module_rope_general_{direction}"
    spec = PathFinder.find_spec(name, [str(Path(package.origin).parent / "jit")])
    if spec is None:
        raise ImportError(f"AITER is missing the prebuilt {name} extension")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, f"rope_cached_2c_{direction}_impl")


@lru_cache(maxsize=2)
def _aiter_kernel(bwd):
    from aiter.ops.rope import rope_cached_2c_bwd, rope_cached_2c_fwd
    return rope_cached_2c_bwd if bwd else rope_cached_2c_fwd


def _aiter_rope(q, k, cos, sin, bwd):
    return _aiter_kernel(bwd)(q, k, cos, sin, 0, False, False)


def _prebuilt_rope(q, k, cos, sin, bwd):
    q_out, k_out = torch.empty_like(q), torch.empty_like(k)
    # NeoX split-half rotation with full-width frequency tables.
    _rope_kernel(bwd)(q_out, k_out, q, k, cos, sin, 0, False, False)
    return q_out, k_out


def _meta(q, k, cos, sin, bwd):
    return torch.empty_like(q), torch.empty_like(k)


def _setup_context(ctx, inputs, output):
    ctx.save_for_backward(inputs[2], inputs[3])


def _backward(ctx, dq, dk):
    cos, sin = ctx.saved_tensors
    dq, dk = torch.ops.turbo_physai.alpamayo2_qk_rope.default(dq, dk, cos, sin, True)
    return dq, dk, None, None, None


_lib.impl("alpamayo2_qk_rope", _aiter_rope if IS_STAGE1 else _prebuilt_rope, "CUDA")
_lib.impl("alpamayo2_qk_rope", _meta, "Meta")
torch.library.register_autograd(
    "turbo_physai::alpamayo2_qk_rope", _backward, setup_context=_setup_context
)


def supports_rope(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    # AITER consumes one full-width frequency row per token, with no table gradients.
    return (
        unsqueeze_dim == 1 and torch.version.hip is not None and q.is_cuda
        and q.ndim == k.ndim == 4 and q.shape[0] == k.shape[0] and q.shape[2:] == k.shape[2:]
        and q.device == k.device == cos.device == sin.device
        and q.dtype == k.dtype == cos.dtype == sin.dtype
        and q.dtype in (torch.float16, torch.bfloat16)
        and cos.shape == sin.shape == (q.shape[0], q.shape[2], q.shape[3])
        and not cos.requires_grad and not sin.requires_grad
    )


def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    """Flatten batch and sequence together so each sample keeps its own MRoPE table."""
    batch, _, length, dim = q.shape
    tokens = batch * length
    q_out, k_out = torch.ops.turbo_physai.alpamayo2_qk_rope.default(
        q.transpose(1, 2).reshape(tokens, 1, q.shape[1], dim),
        k.transpose(1, 2).reshape(tokens, 1, k.shape[1], dim),
        cos.reshape(tokens, 1, 1, dim).contiguous(),
        sin.reshape(tokens, 1, 1, dim).contiguous(),
        False,
    )
    return (
        q_out.reshape(batch, length, q.shape[1], dim).transpose(1, 2),
        k_out.reshape(batch, length, k.shape[1], dim).transpose(1, 2),
    )
