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
    depends_on=("alpamayo2.loss_only_lm_head",),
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


ZERO3_MODULE_COMPILE = group(
    "alpamayo2.zero3_module_compile",
    wrap(
        target='deepspeed.ops.op_builder.dc.DeepCompileBuilder.load',
        replacement='turbo_physai.optimizations.models.alpamayo2.native_deepspeed.native_load_wrapper',
    ),
    wrap(
        target='deepspeed.compile.patch_fake_tensor.patch_fake_tensor',
        replacement='turbo_physai.optimizations.models.alpamayo2.deepspeed_compat.activate_fake_compat_wrapper',
        aliases=('deepspeed.compile.init_z3.patch_fake_tensor',),
    ),
    wrap(
        target='torch._dynamo.variables.builder.wrap_to_fake_tensor_and_record',
        replacement='turbo_physai.optimizations.models.alpamayo2.deepspeed_compat.fake_record_wrapper',
    ),
    wrap(
        target='torch._dynamo.guards.GuardBuilder.TENSOR_MATCH',
        replacement='turbo_physai.optimizations.models.alpamayo2.deepspeed_compat.tensor_match_wrapper',
    ),
    wrap(
        target='torch._subclasses.fake_tensor.FakeTensorMode.from_tensor',
        replacement='turbo_physai.optimizations.models.alpamayo2.deepspeed_compat.fake_from_tensor_wrapper',
    ),
    wrap(
        target='deepspeed.compile.list_schedule.get_node_requirements',
        replacement='turbo_physai.optimizations.models.alpamayo2.deepspeed_compat.node_requirements_wrapper',
    ),
    wrap(
        target="torch._inductor.codegen.triton.TritonKernel.codegen_kernel",
        replacement="turbo_physai.optimizations.models.alpamayo2.zero3_module_regions.reduction_codegen_wrapper",
    ),
    wrap(
        target="deepspeed.compile.init_z3._allow_dynamo_dynamic_parameter_shapes_for_z3",
        replacement="turbo_physai.optimizations.models.alpamayo2.zero3_module_regions.static_parameter_policy_wrapper",
    ),
    wrap(
        target="deepspeed.runtime.engine.DeepSpeedEngine._initialize_deepcompile_native",
        replacement="turbo_physai.optimizations.models.alpamayo2.zero3_module_regions.native_init_wrapper",
    ),
    wrap(
        target="deepspeed.runtime.config.DeepSpeedConfig.__init__",
        replacement="turbo_physai.optimizations.models.alpamayo2.zero3_module_regions.deepspeed_config_wrapper",
    ),
    wrap(
        target="accelerate.accelerator.Accelerator._prepare_deepspeed",
        replacement="turbo_physai.optimizations.models.alpamayo2.zero3_module_regions.accelerator_prepare_wrapper",
    ),
    wrap(
        target="alpamayo2_sft.models.trainable_alpamayo2_super.TrainableAlpamayo2Super.compile",
        replacement="turbo_physai.optimizations.models.alpamayo2.zero3_module_regions.root_compile_wrapper",
    ),
    wrap(
        target="deepspeed.runtime.engine.DeepSpeedEngine.forward",
        replacement="turbo_physai.optimizations.models.alpamayo2.zero3_module_regions.engine_forward_wrapper",
    ),
    wrap(
        target="transformers.models.qwen3_vl.modeling_qwen3_vl.Qwen3VLVisionModel.forward",
        replacement="turbo_physai.optimizations.models.alpamayo2.qwen_regions.vision_forward_wrapper",
    ),
    wrap(
        target="transformers.models.qwen3_vl.modeling_qwen3_vl.Qwen3VLTextModel.forward",
        replacement="turbo_physai.optimizations.models.alpamayo2.qwen_regions.text_forward_wrapper",
    ),
    wrap(
        target="transformers.modeling_flash_attention_utils.lazy_import_flash_attention",
        replacement="turbo_physai.optimizations.models.alpamayo2.qwen_regions.flash_import_wrapper",
    ),
    wrap(
        target="transformers.modeling_flash_attention_utils._flash_attention_forward",
        aliases=("transformers.integrations.flash_attention._flash_attention_forward",),
        replacement="turbo_physai.optimizations.models.alpamayo2.qwen_regions.flash_metadata_wrapper",
    ),
    wrap(
        target="torch.nn.modules.sparse.Embedding.forward",
        replacement="turbo_physai.optimizations.models.alpamayo2.qwen_regions.parameter_forward_wrapper",
    ),
    wrap(
        target="torch.nn.modules.linear.Linear.forward",
        replacement="turbo_physai.optimizations.models.alpamayo2.qwen_regions.parameter_forward_wrapper",
    ),
    depends_on=("alpamayo2.flash_attention",),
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
    ),
    depends_on=("alpamayo2.zero3_module_compile",),
)


GRAD_FLAT_VIEW = group(
    "alpamayo2.grad_flat_view",
    wrap(
        target="deepspeed.runtime.zero.stage3.DeepSpeedZeroOptimizer_Stage3._prepare_fp32_grad_for_sub_group",
        replacement="turbo_physai.optimizations.models.alpamayo2.grad_flat_view.prepare_fp32_grad_wrapper",
    ),
    depends_on=("alpamayo2.zero3_module_compile",),
)


REMOVE_REDUNDANT_PARAM_GATHER = group(
    "alpamayo2.remove_redundant_param_gather",
    wrap(
        target="transformers.integrations.deepspeed.HfDeepSpeedConfig.__init__",
        replacement="turbo_physai.optimizations.models.alpamayo2.remove_redundant_param_gather.config_init_wrapper",
    ),
    depends_on=("alpamayo2.zero3_module_compile",),
)
