# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Alpamayo 2 Super optimization declarations."""

from turbo_physai.engine.definitions import group, wrap


DATALOADER_PADDING_CROP = group(
    "alpamayo2.padding_crop",
    wrap(
        target="alpamayo2_sft.trainer.Alpamayo2SuperTrainer.get_train_dataloader",
        replacement="turbo_physai.optimizations.models.alpamayo2.padding_crop.train_dataloader_wrapper",
    ),
)

FLASH_ATTENTION = group(
    "alpamayo2.flash_attention",
    wrap(
        target="alpamayo2_sft.models.trainable_alpamayo2_super.TrainableAlpamayo2Super.__init__",
        replacement="turbo_physai.optimizations.models.alpamayo2.flash_attention.flash_attention_wrapper",
    ),
)

NON_BLOCKING_H2D = group(
    "alpamayo2.non_blocking_h2d",
    wrap(
        target="transformers.trainer.Trainer.create_accelerator_and_postprocess",
        replacement="turbo_physai.optimizations.models.alpamayo2.non_blocking.non_blocking_wrapper",
    ),
)

CHANNELS_LAST_VISION = group(
    "alpamayo2.channels_last_vision",
    wrap(
        target="transformers.models.qwen3_vl.modeling_qwen3_vl.Qwen3VLVisionPatchEmbed.__init__",
        replacement="turbo_physai.optimizations.models.alpamayo2.channels_last.patch_embed_init_wrapper",
    ),
    wrap(
        target="torch.nn.modules.conv.Conv3d.forward",
        replacement="turbo_physai.optimizations.models.alpamayo2.channels_last.conv3d_forward_wrapper",
        runtime_condition="turbo_physai.optimizations.models.alpamayo2.channels_last.is_patch_projection",
    ),
)


BF16_COMMUNICATION = group(
    "alpamayo2.bf16_communication",
    wrap(
        target="accelerate.utils.dataclasses.DeepSpeedPlugin.set_mixed_precision",
        replacement="turbo_physai.optimizations.models.alpamayo2.bf16_communication.bf16_communication_wrapper",
    ),
)


ZERO3_COMM_OVERLAP = group(
    "alpamayo2.zero3_comm_overlap",
    wrap(
        target="deepspeed.runtime.zero.stage3.DeepSpeedZeroOptimizer_Stage3.__init__",
        replacement="turbo_physai.optimizations.models.alpamayo2.zero3_overlap.optimizer_init_wrapper",
    ),
    wrap(
        target="deepspeed.runtime.zero.stage3.DeepSpeedZeroOptimizer_Stage3._DeepSpeedZeroOptimizer_Stage3__avg_scatter_grads",
        replacement="turbo_physai.optimizations.models.alpamayo2.zero3_overlap.gradient_reduce_wrapper",
    ),
    wrap(
        target="deepspeed.runtime.zero.stage3.DeepSpeedZeroOptimizer_Stage3.destroy",
        replacement="turbo_physai.optimizations.models.alpamayo2.zero3_overlap.optimizer_destroy_wrapper",
    ),
)


LOSS_ONLY_LM_HEAD = group(
    "alpamayo2.loss_only_lm_head",
    wrap(
        target="alpamayo2_sft.models.trainable_alpamayo2_super.TrainableAlpamayo2Super.forward",
        replacement="turbo_physai.optimizations.models.alpamayo2.loss_only_lm_head.forward_wrapper",
    ),
)


GRAD_NORM_COMPILE = group(
    "alpamayo2.grad_norm_compile",
    wrap(
        target="deepspeed.runtime.zero.stage3.DeepSpeedZeroOptimizer_Stage3.get_grad_norm_direct",
        replacement="turbo_physai.optimizations.models.alpamayo2.grad_norm_compile.compile_grad_norm",
        runtime_condition="turbo_physai.optimizations.models.alpamayo2.grad_norm_compile.supports_grad_norm",
    ),
)


GRAD_FLAT_VIEW = group(
    "alpamayo2.grad_flat_view",
    wrap(
        target="deepspeed.runtime.zero.stage3.DeepSpeedZeroOptimizer_Stage3._prepare_fp32_grad_for_sub_group",
        replacement="turbo_physai.optimizations.models.alpamayo2.grad_flat_view.prepare_fp32_grad_wrapper",
    ),
)


REMOVE_REDUNDANT_PARAM_GATHER = group(
    "alpamayo2.remove_redundant_param_gather",
    wrap(
        target="transformers.integrations.deepspeed.HfDeepSpeedConfig.__init__",
        replacement="turbo_physai.optimizations.models.alpamayo2.remove_redundant_param_gather.config_init_wrapper",
    ),
)
