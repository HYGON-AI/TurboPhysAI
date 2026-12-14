# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Kairos 3.2 HCU adaptation and optimization declarations.

Importing this module registers all Kairos 3.2 OptimizationGroups without
importing torch or kairos runtime modules.
"""

from __future__ import annotations

from ....engine.definitions import group, replace, wrap

IMPL = "kairos.pipelines.diffsynth._impl"
APEX = f"{IMPL}.apex_modified.fused_layer_norm"
FLA = f"{IMPL}.fla_local"
WAM = f"{IMPL}.pipelines.aceworld_video_3_1_pre_wam"
DIT = f"{IMPL}.models.aceworld_dit_3_1_pre"
BLOCKS = f"{IMPL}.models.multi_dit_wrapper"
QWEN = f"{IMPL}.models.wan_video_text_encoder_qwen3_5.Qwen3_5_TextEncoder"
VAE = f"{IMPL}.models.wan_video_vae"
SCHEDULER = f"{IMPL}.schedulers.flow_match.FlowMatchScheduler"
ZERO = "deepspeed.runtime.zero.stage_1_and_2"
COMMON = "turbo_physai.optimizations.common"

INDUCTOR_CACHE_COMPAT = group(
    "kairos32.compat.inductor_cache",
    replace(
        "kairos.commons.inductor_atomic_autotune_cache.install",
        f"{__package__}.inductor_cache_compat.install",
    ),
)

APEX_FUSED_NORM_COMPAT = group(
    "kairos32.compat.apex_fused_norm",
    *(
        wrap(f"{APEX}.{name}", f"{__package__}.apex_compat.apex_fused_norm_wrapper")
        for name in (
            "FusedLayerNorm.__init__",
            "FusedRMSNorm.__init__",
            "fused_layer_norm_affine",
            "fused_layer_norm",
            "fused_rms_norm_affine",
            "fused_rms_norm",
        )
    ),
)

FLA_TRITON_AUTOTUNE_COMPAT = group(
    "kairos32.compat.fla_triton_autotune",
    wrap(
        f"{FLA}.modules.convolution.causal_conv1d_bwd",
        f"{__package__}.fla_autotune.causal_conv1d_bwd_wrapper",
    ),
    wrap(f"{FLA}.modules.grpo.fused_grpo_loss", f"{__package__}.fla_autotune.grpo_loss_wrapper"),
    wrap(
        f"{FLA}.ops.common.chunk_delta_h.chunk_gated_delta_rule_fwd_h",
        f"{__package__}.fla_autotune.chunk_delta_h_fwd_wrapper",
        aliases=tuple(
            f"{FLA}.ops.{op}.chunk.chunk_gated_delta_rule_fwd_h"
            for op in ("gated_delta_rule", "delta_rule", "comba", "kda")
        ),
    ),
    wrap(
        f"{FLA}.ops.utils.index.prepare_position_ids",
        f"{__package__}.fla_autotune.prepare_position_ids_wrapper",
        aliases=(f"{FLA}.ops.utils.prepare_position_ids",),
    ),
    wrap(
        f"{FLA}.ops.utils.logsumexp.logsumexp_fwd",
        f"{__package__}.fla_autotune.logsumexp_fwd_wrapper",
        aliases=(
            f"{FLA}.ops.utils.logsumexp_fwd",
            f"{FLA}.modules.fused_linear_cross_entropy.logsumexp_fwd",
        ),
    ),
    wrap(
        f"{FLA}.ops.utils.pack.pack_sequence_fwdbwd",
        f"{__package__}.fla_autotune.pack_sequence_wrapper",
    ),
    wrap(
        f"{FLA}.ops.utils.pack.unpack_sequence_fwdbwd",
        f"{__package__}.fla_autotune.pack_sequence_wrapper",
    ),
)

RUNTIME_SYNC_AND_CACHE = group(
    "kairos32.runtime.sync_and_cache",
    wrap(
        f"{IMPL}.trainers.utils.ModelLogger.on_step_end",
        f"{__package__}.sync_and_cache.optimizer_step_wrapper",
    ),
    wrap(
        "kairos.commons.trainers.gpu_sharded_ema.GpuShardedEMA.save",
        f"{__package__}.sync_and_cache.ema_save_wrapper",
    ),
    replace(f"{DIT}.cacher_hook", f"{__package__}.sync_and_cache.noop_cacher_hook"),
    wrap(
        f"{WAM}.WanVideoPipelineACE.training_loss",
        f"{__package__}.sync_and_cache.training_loss_skip_barrier_wrapper",
    ),
)

RUNTIME_STEP_GC_GUARD = group(
    "kairos32.runtime.step_gc_guard",
    wrap(
        "kairos.pipelines.diffsynth.diffsynth_wan_video_pipeline.WanTrainingModule.forward",
        f"{__package__}.sync_and_cache.wan_training_forward_wrapper",
        collect_target_hash=False,
    ),
    wrap(
        "accelerate.Accelerator.backward",
        f"{__package__}.sync_and_cache.accelerator_backward_wrapper",
        collect_target_hash=False,
    ),
    wrap(
        "torch.cuda.empty_cache",
        f"{__package__}.sync_and_cache.cuda_empty_cache_wrapper",
        collect_target_hash=False,
    ),
)

QWEN_BATCH_ENCODE = group(
    "kairos32.encoders.qwen_batch",
    wrap(f"{QWEN}.__init__", f"{__package__}.qwen_encoder.qwen_text_encoder_init_wrapper"),
    replace(
        f"{QWEN}._get_qwen_prompt_embeds",
        f"{__package__}.qwen_encoder.get_qwen_prompt_embeds_batched",
    ),
)

VAE_BATCH_AND_REUSE = group(
    "kairos32.encoders.vae_batch_and_reuse",
    wrap(f"{VAE}.patchify", f"{__package__}.vae_embedder.vae_patchify_wrapper"),
    wrap(f"{VAE}.VideoVAE38_.encode", f"{__package__}.vae_embedder.vae_encoder_layout_wrapper"),
    wrap(f"{VAE}.WanVideoVAE.encode", f"{__package__}.vae_embedder.wan_vae_encode_wrapper"),
    wrap(
        f"{WAM}.WanVideoUnit_ImageEmbedderFused.__init__",
        f"{__package__}.vae_embedder.image_embedder_fused_init_wrapper",
    ),
    replace(
        f"{WAM}.WanVideoUnit_ImageEmbedderFused.process",
        f"{__package__}.vae_embedder.image_embedder_fused_process",
    ),
)

SCHEDULER_GPU_CACHE = group(
    "kairos32.scheduler.gpu_cache",
    wrap(f"{SCHEDULER}.__init__", f"{__package__}.scheduler_cache.scheduler_init_wrapper"),
    wrap(
        f"{SCHEDULER}.set_timesteps",
        f"{__package__}.scheduler_cache.scheduler_set_timesteps_wrapper",
    ),
    replace(f"{SCHEDULER}.add_noise", f"{__package__}.scheduler_cache.scheduler_add_noise"),
    replace(
        f"{SCHEDULER}.training_weight", f"{__package__}.scheduler_cache.scheduler_training_weight"
    ),
    wrap(
        f"{WAM}.WanVideoPipelineACE._video_loss_weight",
        f"{__package__}.scheduler_cache.video_loss_weight_wrapper",
    ),
)

DIT_REAL_ROPE = group(
    "kairos32.dit.real_rope",
    wrap(f"{APEX}.FusedRMSNorm.forward", f"{__package__}.dit_ops.native_rms_norm_wrapper"),
    replace(f"{DIT}.rope_apply", f"{__package__}.dit_ops.rope_apply_real"),
    replace(f"{DIT}.rope_apply_for3d", f"{__package__}.dit_ops.rope_apply_for3d_real"),
    wrap(
        f"{BLOCKS}.real_dit_block_forward_get_qkv",
        f"{__package__}.dit_ops.real_dit_block_forward_get_qkv_wrapper",
    ),
)

FUSED_ADAMW = group(
    "kairos32.optim.fused_adamw",
    wrap(
        "torch.optim.AdamW",
        f"{COMMON}.pytorch.optim.adamw_fused_wrapper",
        collect_target_hash=False,
    ),
)

ZERO1_FAST_OPS = group(
    "kairos32.zero1.fast_ops",
    wrap(
        f"{ZERO}.DeepSpeedZeroOptimizer.allreduce_and_copy",
        f"{__package__}.zero1_fast_ops.allreduce_and_copy_wrapper",
        collect_target_hash=False,
    ),
    wrap(
        "torch._utils._flatten_dense_tensors",
        f"{COMMON}.pytorch.optim.fast_flatten_dense_tensors_wrapper",
        aliases=(f"{ZERO}._flatten_dense_tensors",),
        collect_target_hash=False,
    ),
    wrap(
        f"{ZERO}.DeepSpeedZeroOptimizer.get_grad_norm_direct",
        f"{COMMON}.deepspeed.zero.fast_get_grad_norm_direct_wrapper",
        collect_target_hash=False,
    ),
    wrap(
        "accelerate.Accelerator.__init__",
        f"{__package__}.zero1_fast_ops.accelerator_zero1_buckets_wrapper",
        collect_target_hash=False,
    ),
)

SELECTIVE_GRAD_CKPT = group(
    "kairos32.dit.selective_grad_ckpt",
    wrap(f"{BLOCKS}.flex_attn_compiled", f"{__package__}.dit_ops.flex_dispatch_wrapper"),
    wrap(
        f"{BLOCKS}.mot_dit_blocks_forward",
        f"{__package__}.selective_grad_ckpt.mot_dit_blocks_forward_wrapper",
        aliases=(f"{WAM}.mot_dit_blocks_forward",),
    ),
)
