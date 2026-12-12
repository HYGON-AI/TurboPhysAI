# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Kairos 3.2 HCU adaptation and optimization declarations.

Importing this module registers all Kairos 3.2 OptimizationGroups without
importing torch or kairos runtime modules.
"""

from __future__ import annotations

from ....engine.definitions import group, replace, wrap

# --- Compatibility: PyTorch >= 2.7/2.13 Inductor autotune cache ---------------
INDUCTOR_CACHE_COMPAT = group(
    "kairos32.compat.inductor_cache",
    replace(
        target="kairos.commons.inductor_atomic_autotune_cache.install",
        replacement=(
            "turbo_physai.optimizations.models.kairos32.inductor_cache_compat.install"
        ),
    ),
)

# --- Apex 1.7.0 HCU fused norm backward signature compatibility ---------------
APEX_FUSED_NORM_COMPAT = group(
    "kairos32.compat.apex_fused_norm",
    wrap(
        target=(
            "kairos.pipelines.diffsynth._impl.apex_modified.fused_layer_norm."
            "FusedLayerNorm.__init__"
        ),
        replacement=(
            "turbo_physai.optimizations.models.kairos32.apex_compat."
            "apex_fused_norm_wrapper"
        ),
    ),
    wrap(
        target=(
            "kairos.pipelines.diffsynth._impl.apex_modified.fused_layer_norm."
            "FusedRMSNorm.__init__"
        ),
        replacement=(
            "turbo_physai.optimizations.models.kairos32.apex_compat."
            "apex_fused_norm_wrapper"
        ),
    ),
    wrap(
        target=(
            "kairos.pipelines.diffsynth._impl.apex_modified.fused_layer_norm."
            "fused_layer_norm_affine"
        ),
        replacement=(
            "turbo_physai.optimizations.models.kairos32.apex_compat."
            "apex_fused_norm_wrapper"
        ),
    ),
    wrap(
        target=(
            "kairos.pipelines.diffsynth._impl.apex_modified.fused_layer_norm."
            "fused_layer_norm"
        ),
        replacement=(
            "turbo_physai.optimizations.models.kairos32.apex_compat."
            "apex_fused_norm_wrapper"
        ),
    ),
    wrap(
        target=(
            "kairos.pipelines.diffsynth._impl.apex_modified.fused_layer_norm."
            "fused_rms_norm_affine"
        ),
        replacement=(
            "turbo_physai.optimizations.models.kairos32.apex_compat."
            "apex_fused_norm_wrapper"
        ),
    ),
    wrap(
        target=(
            "kairos.pipelines.diffsynth._impl.apex_modified.fused_layer_norm."
            "fused_rms_norm"
        ),
        replacement=(
            "turbo_physai.optimizations.models.kairos32.apex_compat."
            "apex_fused_norm_wrapper"
        ),
    ),
)

# --- Bundled fla_local Triton autotune limits for HCU BW ----------------------
FLA_TRITON_AUTOTUNE_COMPAT = group(
    "kairos32.compat.fla_triton_autotune",
    wrap(
        target=(
            "kairos.pipelines.diffsynth._impl.fla_local.modules.convolution."
            "causal_conv1d_bwd"
        ),
        replacement=(
            "turbo_physai.optimizations.models.kairos32.fla_autotune."
            "causal_conv1d_bwd_wrapper"
        ),
    ),
    wrap(
        target=(
            "kairos.pipelines.diffsynth._impl.fla_local.modules.grpo." "fused_grpo_loss"
        ),
        replacement=(
            "turbo_physai.optimizations.models.kairos32.fla_autotune."
            "grpo_loss_wrapper"
        ),
    ),
    wrap(
        target=(
            "kairos.pipelines.diffsynth._impl.fla_local.ops.common.chunk_delta_h."
            "chunk_gated_delta_rule_fwd_h"
        ),
        aliases=(
            "kairos.pipelines.diffsynth._impl.fla_local.ops.gated_delta_rule.chunk."
            "chunk_gated_delta_rule_fwd_h",
            "kairos.pipelines.diffsynth._impl.fla_local.ops.delta_rule.chunk."
            "chunk_gated_delta_rule_fwd_h",
            "kairos.pipelines.diffsynth._impl.fla_local.ops.comba.chunk."
            "chunk_gated_delta_rule_fwd_h",
            "kairos.pipelines.diffsynth._impl.fla_local.ops.kda.chunk."
            "chunk_gated_delta_rule_fwd_h",
        ),
        replacement=(
            "turbo_physai.optimizations.models.kairos32.fla_autotune."
            "chunk_delta_h_fwd_wrapper"
        ),
    ),
    wrap(
        target=(
            "kairos.pipelines.diffsynth._impl.fla_local.ops.utils.index."
            "prepare_position_ids"
        ),
        aliases=(
            "kairos.pipelines.diffsynth._impl.fla_local.ops.utils."
            "prepare_position_ids",
        ),
        replacement=(
            "turbo_physai.optimizations.models.kairos32.fla_autotune."
            "prepare_position_ids_wrapper"
        ),
    ),
    wrap(
        target=(
            "kairos.pipelines.diffsynth._impl.fla_local.ops.utils.logsumexp."
            "logsumexp_fwd"
        ),
        aliases=(
            "kairos.pipelines.diffsynth._impl.fla_local.ops.utils.logsumexp_fwd",
            "kairos.pipelines.diffsynth._impl.fla_local.modules."
            "fused_linear_cross_entropy.logsumexp_fwd",
        ),
        replacement=(
            "turbo_physai.optimizations.models.kairos32.fla_autotune."
            "logsumexp_fwd_wrapper"
        ),
    ),
    wrap(
        target=(
            "kairos.pipelines.diffsynth._impl.fla_local.ops.utils.pack."
            "pack_sequence_fwdbwd"
        ),
        replacement=(
            "turbo_physai.optimizations.models.kairos32.fla_autotune."
            "pack_sequence_wrapper"
        ),
    ),
    wrap(
        target=(
            "kairos.pipelines.diffsynth._impl.fla_local.ops.utils.pack."
            "unpack_sequence_fwdbwd"
        ),
        replacement=(
            "turbo_physai.optimizations.models.kairos32.fla_autotune."
            "pack_sequence_wrapper"
        ),
    ),
)

# --- OPT-01: Remove debug barriers and per-block backward empty_cache ---------
RUNTIME_SYNC_AND_CACHE = group(
    "kairos32.runtime.sync_and_cache",
    wrap(
        target="kairos.pipelines.diffsynth._impl.trainers.utils.ModelLogger.on_step_end",
        replacement="turbo_physai.optimizations.models.kairos32.sync_and_cache.optimizer_step_wrapper",
    ),
    wrap(
        target="kairos.commons.trainers.gpu_sharded_ema.GpuShardedEMA.save",
        replacement="turbo_physai.optimizations.models.kairos32.sync_and_cache.ema_save_wrapper",
    ),
    replace(
        target=(
            "kairos.pipelines.diffsynth._impl.models.aceworld_dit_3_1_pre."
            "cacher_hook"
        ),
        replacement=(
            "turbo_physai.optimizations.models.kairos32.sync_and_cache."
            "noop_cacher_hook"
        ),
    ),
    wrap(
        target=(
            "kairos.pipelines.diffsynth._impl.pipelines.aceworld_video_3_1_pre_wam."
            "WanVideoPipelineACE.training_loss"
        ),
        replacement=(
            "turbo_physai.optimizations.models.kairos32.sync_and_cache."
            "training_loss_skip_barrier_wrapper"
        ),
    ),
)

# --- OPT-01: Freeze GC and suppress per-step empty_cache() in train loop -----
RUNTIME_STEP_GC_GUARD = group(
    "kairos32.runtime.step_gc_guard",
    wrap(
        target=(
            "kairos.pipelines.diffsynth.diffsynth_wan_video_pipeline."
            "WanTrainingModule.forward"
        ),
        replacement=(
            "turbo_physai.optimizations.models.kairos32.sync_and_cache."
            "wan_training_forward_wrapper"
        ),
        collect_target_hash=False,
    ),
    wrap(
        target="accelerate.Accelerator.backward",
        replacement=(
            "turbo_physai.optimizations.models.kairos32.sync_and_cache."
            "accelerator_backward_wrapper"
        ),
        collect_target_hash=False,
    ),
    wrap(
        target="torch.cuda.empty_cache",
        replacement=(
            "turbo_physai.optimizations.models.kairos32.sync_and_cache."
            "cuda_empty_cache_wrapper"
        ),
        collect_target_hash=False,
    ),
)

# --- OPT-02: Batched Qwen3.5 VLM text+image encoding & optional prompt cache --
QWEN_BATCH_ENCODE = group(
    "kairos32.encoders.qwen_batch",
    wrap(
        target=(
            "kairos.pipelines.diffsynth._impl.models.wan_video_text_encoder_qwen3_5."
            "Qwen3_5_TextEncoder.__init__"
        ),
        replacement=(
            "turbo_physai.optimizations.models.kairos32.qwen_encoder."
            "qwen_text_encoder_init_wrapper"
        ),
    ),
    replace(
        target=(
            "kairos.pipelines.diffsynth._impl.models.wan_video_text_encoder_qwen3_5."
            "Qwen3_5_TextEncoder._get_qwen_prompt_embeds"
        ),
        replacement=(
            "turbo_physai.optimizations.models.kairos32.qwen_encoder."
            "get_qwen_prompt_embeds_batched"
        ),
    ),
)

# --- OPT-02: Batched Wan2.2 VAE encoding & frame-0 latent reuse ---------------
VAE_BATCH_AND_REUSE = group(
    "kairos32.encoders.vae_batch_and_reuse",
    wrap(
        target="kairos.pipelines.diffsynth._impl.models.wan_video_vae.patchify",
        replacement="turbo_physai.optimizations.models.kairos32.vae_embedder.vae_patchify_wrapper",
    ),
    wrap(
        target="kairos.pipelines.diffsynth._impl.models.wan_video_vae.VideoVAE38_.encode",
        replacement="turbo_physai.optimizations.models.kairos32.vae_embedder.vae_encoder_layout_wrapper",
    ),
    wrap(
        target="kairos.pipelines.diffsynth._impl.models.wan_video_vae.WanVideoVAE.encode",
        replacement=(
            "turbo_physai.optimizations.models.kairos32.vae_embedder."
            "wan_vae_encode_wrapper"
        ),
    ),
    wrap(
        target=(
            "kairos.pipelines.diffsynth._impl.pipelines.aceworld_video_3_1_pre_wam."
            "WanVideoUnit_ImageEmbedderFused.__init__"
        ),
        replacement=(
            "turbo_physai.optimizations.models.kairos32.vae_embedder."
            "image_embedder_fused_init_wrapper"
        ),
    ),
    replace(
        target=(
            "kairos.pipelines.diffsynth._impl.pipelines.aceworld_video_3_1_pre_wam."
            "WanVideoUnit_ImageEmbedderFused.process"
        ),
        replacement=(
            "turbo_physai.optimizations.models.kairos32.vae_embedder."
            "image_embedder_fused_process"
        ),
    ),
)

# --- OPT-02: GPU-cached FlowMatchScheduler & GPU video loss weight ------------
SCHEDULER_GPU_CACHE = group(
    "kairos32.scheduler.gpu_cache",
    wrap(
        target=(
            "kairos.pipelines.diffsynth._impl.schedulers.flow_match."
            "FlowMatchScheduler.__init__"
        ),
        replacement=(
            "turbo_physai.optimizations.models.kairos32.scheduler_cache."
            "scheduler_init_wrapper"
        ),
    ),
    wrap(
        target=(
            "kairos.pipelines.diffsynth._impl.schedulers.flow_match."
            "FlowMatchScheduler.set_timesteps"
        ),
        replacement=(
            "turbo_physai.optimizations.models.kairos32.scheduler_cache."
            "scheduler_set_timesteps_wrapper"
        ),
    ),
    replace(
        target=(
            "kairos.pipelines.diffsynth._impl.schedulers.flow_match."
            "FlowMatchScheduler.add_noise"
        ),
        replacement=(
            "turbo_physai.optimizations.models.kairos32.scheduler_cache."
            "scheduler_add_noise"
        ),
    ),
    replace(
        target=(
            "kairos.pipelines.diffsynth._impl.schedulers.flow_match."
            "FlowMatchScheduler.training_weight"
        ),
        replacement=(
            "turbo_physai.optimizations.models.kairos32.scheduler_cache."
            "scheduler_training_weight"
        ),
    ),
    wrap(
        target=(
            "kairos.pipelines.diffsynth._impl.pipelines.aceworld_video_3_1_pre_wam."
            "WanVideoPipelineACE._video_loss_weight"
        ),
        replacement=(
            "turbo_physai.optimizations.models.kairos32.scheduler_cache."
            "video_loss_weight_wrapper"
        ),
    ),
)

# --- OPT-03: FP32 real RoPE & skip redundant block.modulation.to(...) ---------
DIT_REAL_ROPE = group(
    "kairos32.dit.real_rope",
    wrap(
        target="kairos.pipelines.diffsynth._impl.apex_modified.fused_layer_norm.FusedRMSNorm.forward",
        replacement="turbo_physai.optimizations.models.kairos32.dit_ops.native_rms_norm_wrapper",
    ),
    replace(
        target=(
            "kairos.pipelines.diffsynth._impl.models.aceworld_dit_3_1_pre." "rope_apply"
        ),
        replacement=(
            "turbo_physai.optimizations.models.kairos32.dit_ops.rope_apply_real"
        ),
    ),
    replace(
        target=(
            "kairos.pipelines.diffsynth._impl.models.aceworld_dit_3_1_pre."
            "rope_apply_for3d"
        ),
        replacement=(
            "turbo_physai.optimizations.models.kairos32.dit_ops.rope_apply_for3d_real"
        ),
    ),
    wrap(
        target=(
            "kairos.pipelines.diffsynth._impl.models.multi_dit_wrapper."
            "real_dit_block_forward_get_qkv"
        ),
        replacement=(
            "turbo_physai.optimizations.models.kairos32.dit_ops."
            "real_dit_block_forward_get_qkv_wrapper"
        ),
    ),
)

# --- OPT-03: Default fused=True for torch.optim.AdamW -------------------------
FUSED_ADAMW = group(
    "kairos32.optim.fused_adamw",
    wrap(
        target="torch.optim.AdamW",
        replacement="turbo_physai.optimizations.common.pytorch.optim.adamw_fused_wrapper",
        collect_target_hash=False,
    ),
)

# --- OPT-03 & OPT-04: Fast ZeRO-1 flatten, _foreach_norm & 200M buckets -------
ZERO1_FAST_OPS = group(
    "kairos32.zero1.fast_ops",
    wrap(
        target="deepspeed.runtime.zero.stage_1_and_2.DeepSpeedZeroOptimizer.allreduce_and_copy",
        replacement="turbo_physai.optimizations.models.kairos32.zero1_fast_ops.allreduce_and_copy_wrapper",
        collect_target_hash=False,
    ),
    wrap(
        target="torch._utils._flatten_dense_tensors",
        aliases=("deepspeed.runtime.zero.stage_1_and_2._flatten_dense_tensors",),
        replacement=(
            "turbo_physai.optimizations.common.pytorch.optim."
            "fast_flatten_dense_tensors_wrapper"
        ),
        collect_target_hash=False,
    ),
    wrap(
        target=(
            "deepspeed.runtime.zero.stage_1_and_2.DeepSpeedZeroOptimizer."
            "get_grad_norm_direct"
        ),
        replacement=(
            "turbo_physai.optimizations.common.deepspeed.zero."
            "fast_get_grad_norm_direct_wrapper"
        ),
        collect_target_hash=False,
    ),
    wrap(
        target="accelerate.Accelerator.__init__",
        replacement=(
            "turbo_physai.optimizations.models.kairos32.zero1_fast_ops."
            "accelerator_zero1_buckets_wrapper"
        ),
        collect_target_hash=False,
    ),
)

# --- OPT-04: Selective per-layer gradient checkpointing -----------------------
SELECTIVE_GRAD_CKPT = group(
    "kairos32.dit.selective_grad_ckpt",
    wrap(
        target="kairos.pipelines.diffsynth._impl.models.multi_dit_wrapper.flex_attn_compiled",
        replacement="turbo_physai.optimizations.models.kairos32.dit_ops.flex_dispatch_wrapper",
    ),
    wrap(
        target=(
            "kairos.pipelines.diffsynth._impl.models.multi_dit_wrapper."
            "mot_dit_blocks_forward"
        ),
        aliases=(
            "kairos.pipelines.diffsynth._impl.pipelines.aceworld_video_3_1_pre_wam."
            "mot_dit_blocks_forward",
        ),
        replacement=(
            "turbo_physai.optimizations.models.kairos32.selective_grad_ckpt."
            "mot_dit_blocks_forward_wrapper"
        ),
    ),
)
