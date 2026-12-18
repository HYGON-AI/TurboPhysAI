# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""OpenWAM model preparation and Turbo-configured optimization helpers."""

import logging
import os
from .settings import enabled, value as value
from .launch import configure_backends as configure_backends

logger = logging.getLogger(__name__)


def compile_disabled() -> bool:
    """Return True when TurboPhysAI's global torch.compile kill switch is set."""
    return os.getenv("TURBO_PHYSAI_DISABLE_TORCH_COMPILE", "0") == "1"


def inductor_options() -> dict:
    """Build TorchInductor compile options while preserving BF16 rounding."""
    import torch._inductor

    return (
        {"emulate_precision_casts": True}
        if "emulate_precision_casts" in torch._inductor.list_options()
        else {}
    )


def configure_zero(config: dict) -> None:
    if (enabled("zero_scaled_pack") or enabled("zero_norm_overlap")) and not enabled(
        "zero_reduce_scatter"
    ):
        raise ValueError(
            "ZeRO scaled packing and norm overlap require zero_reduce_scatter"
        )
    if enabled("host_async"):
        from turbo_physai.optimizations.models.openwam.host_async import (
            configure_deepspeed,
        )

        configure_deepspeed(config)
    if enabled("zero_reduce_scatter") or enabled("online_encode"):
        zero = config["zero_optimization"]
        if zero.get("stage") != 2:
            raise ValueError(
                "ReduceScatter and online encoding currently require ZeRO-2"
            )
        if enabled("zero_reduce_scatter"):
            zero.update(
                reduce_scatter=True,
                contiguous_gradients=True,
                use_multi_rank_bucket_allreduce=True,
                overlap_comm=True,
            )
    if enabled("deferred_gather") and config["zero_optimization"].get("stage") != 2:
        raise ValueError("deferred_gather currently requires ZeRO-2")
    if enabled("zero_overflow_fast") and config["zero_optimization"].get("stage") != 2:
        raise ValueError("zero_overflow_fast currently requires ZeRO-2")
    zero = config.get("zero_optimization", {})
    if zero.get("stage") == 2:
        bucket_size = value("zero_reduce_bucket_size", 100_000_000)
        if bucket_size:
            zero.setdefault("reduce_bucket_size", int(bucket_size))
    if enabled("zero_overlap"):
        zero = config["zero_optimization"]
        zero.update(overlap_comm=True, contiguous_gradients=True)
        # Keep activation headroom while preserving explicit caller configurations.
        # Bucket size is in elements, not bytes.
        if zero.get("stage") == 2:
            zero.setdefault("reduce_bucket_size", 100_000_000)
            import torch

            # PyTorch also prioritizes CUBLASLT_WORKSPACE_SIZE on HIP. Preserve
            # either explicit override; this default is in KiB (32 MiB).
            if (
                torch.version.hip
                and os.environ.get("TORCH_BLAS_PREFER_HIPBLASLT") == "1"
                and "CUBLASLT_WORKSPACE_SIZE" not in os.environ
                and "HIPBLASLT_WORKSPACE_SIZE" not in os.environ
            ):
                os.environ["HIPBLASLT_WORKSPACE_SIZE"] = "32768"


def prepare_model(architecture) -> None:
    """Prepare SAC and model optimizations before DeepSpeed."""
    from turbo_physai.optimizations.models.openwam.sac import prepare

    prepare(architecture)
    layout = enabled("vae_channels_last")
    compile_vae = False
    if enabled("global_compile"):
        from .global_compile import compile_scope

        compile_vae = "vae" in compile_scope()
    if not (layout or compile_vae):
        return

    backbone = getattr(architecture, "video_backbone", None)
    vae = getattr(backbone, "vae", None)
    if vae is None:
        return
    if layout:
        from turbo_physai.optimizations.common.pytorch.memory_format import (
            apply_channels_last_conv_weights,
        )

        apply_channels_last_conv_weights(vae, force=True)
    if compile_vae and not compile_disabled():
        from .global_compile import compile_vae_encoder

        compile_vae_encoder(vae)


def prepare_runtime_constants(architecture) -> None:
    """Stage small, immutable VAE scale constants after Accelerate device placement."""
    if not enabled("constant_cache"):
        return
    backbone = getattr(architecture, "video_backbone", None)
    if backbone is None:
        return
    vae = getattr(backbone, "vae", None)
    if vae is not None and hasattr(vae, "prepare_scale_cache"):
        vae.prepare_scale_cache()
