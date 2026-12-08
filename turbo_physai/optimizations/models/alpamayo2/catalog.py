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

BF16_COMMUNICATION = group(
    "alpamayo2.bf16_communication",
    wrap(
        target="accelerate.utils.dataclasses.DeepSpeedPlugin.set_mixed_precision",
        replacement="turbo_physai.optimizations.models.alpamayo2.bf16_communication.bf16_communication_wrapper",
    ),
)


ZERO3_MODULE_COMPILE = group(
    "alpamayo2.zero3_module_compile",
    wrap(
        target="cpuinfo.cpuinfo.get_cpu_info",
        aliases=("cpuinfo.get_cpu_info", "deepspeed.ops.adam.cpu_adam.get_cpu_info"),
        replacement="turbo_physai.optimizations.models.alpamayo2.compile_main.cpu_info_wrapper",
    ),
    wrap(
        target="deepspeed.runtime.zero.stage3.DeepSpeedZeroOptimizer_Stage3.__init__",
        replacement="turbo_physai.optimizations.models.alpamayo2.compile_main.offload_optimizer_init_wrapper",
    ),
    wrap(
        target="deepspeed.runtime.zero.stage3.DeepSpeedZeroOptimizer_Stage3._get_norm_groups",
        replacement="turbo_physai.optimizations.models.alpamayo2.compile_main.offload_norm_groups_wrapper",
    ),
    wrap(
        target="deepspeed.runtime.zero.stage3.DeepSpeedZeroOptimizer_Stage3._prepare_sub_group",
        replacement="turbo_physai.optimizations.models.alpamayo2.compile_main.offload_prepare_sub_group_wrapper",
    ),
    wrap(
        target="deepspeed.runtime.zero.stage3.DeepSpeedZeroOptimizer_Stage3.unscale_and_clip_grads",
        replacement="turbo_physai.optimizations.models.alpamayo2.compile_main.offload_unscale_clip_wrapper",
    ),
    wrap(
        target="deepspeed.runtime.zero.stage3.DeepSpeedZeroOptimizer_Stage3._release_sub_group",
        replacement="turbo_physai.optimizations.models.alpamayo2.compile_main.offload_release_sub_group_wrapper",
    ),
    wrap(
        target='deepspeed.compile.patch_fake_tensor.patch_fake_tensor',
        replacement='turbo_physai.optimizations.models.alpamayo2.compile_compat.activate_fake_compat_wrapper',
        aliases=('deepspeed.compile.init_z3.patch_fake_tensor',),
    ),
    wrap(
        target='torch._dynamo.variables.builder.wrap_to_fake_tensor_and_record',
        replacement='turbo_physai.optimizations.models.alpamayo2.compile_compat.fake_record_wrapper',
    ),
    wrap(
        target='torch._dynamo.guards.GuardBuilder.TENSOR_MATCH',
        replacement='turbo_physai.optimizations.models.alpamayo2.compile_compat.tensor_match_wrapper',
    ),
    wrap(
        target='torch._subclasses.fake_tensor.FakeTensorMode.from_tensor',
        replacement='turbo_physai.optimizations.models.alpamayo2.compile_compat.fake_from_tensor_wrapper',
    ),
    wrap(
        target='deepspeed.compile.list_schedule.get_node_requirements',
        replacement='turbo_physai.optimizations.models.alpamayo2.compile_compat.node_requirements_wrapper',
    ),
    wrap(
        target="torch._inductor.codegen.triton.TritonKernel.codegen_kernel",
        replacement="turbo_physai.optimizations.models.alpamayo2.compile_main.reduction_codegen_wrapper",
    ),
    wrap(
        target="deepspeed.compile.init_z3._allow_dynamo_dynamic_parameter_shapes_for_z3",
        replacement="turbo_physai.optimizations.models.alpamayo2.compile_main.static_parameter_policy_wrapper",
    ),
    wrap(
        target="deepspeed.runtime.config.DeepSpeedConfig.__init__",
        replacement="turbo_physai.optimizations.models.alpamayo2.compile_main.deepspeed_config_wrapper",
    ),
    wrap(
        target="accelerate.accelerator.Accelerator._prepare_deepspeed",
        replacement="turbo_physai.optimizations.models.alpamayo2.compile_main.accelerator_prepare_wrapper",
    ),
    wrap(
        target="alpamayo2_sft.models.trainable_alpamayo2_super.TrainableAlpamayo2Super.compile",
        replacement="turbo_physai.optimizations.models.alpamayo2.compile_main.root_compile_wrapper",
    ),
    wrap(
        target="deepspeed.runtime.engine.DeepSpeedEngine.forward",
        replacement="turbo_physai.optimizations.models.alpamayo2.compile_main.engine_forward_wrapper",
    ),
    wrap(
        target="transformers.models.qwen3_vl.modeling_qwen3_vl.Qwen3VLVisionModel.forward",
        replacement="turbo_physai.optimizations.models.alpamayo2.compile_prepare.vision_forward_wrapper",
    ),
    wrap(
        target="transformers.models.qwen3_vl.modeling_qwen3_vl.Qwen3VLTextModel.forward",
        replacement="turbo_physai.optimizations.models.alpamayo2.compile_prepare.text_forward_wrapper",
    ),
    wrap(
        target="transformers.modeling_flash_attention_utils.lazy_import_flash_attention",
        replacement="turbo_physai.optimizations.models.alpamayo2.compile_prepare.flash_import_wrapper",
    ),
    wrap(
        target="transformers.modeling_flash_attention_utils._flash_attention_forward",
        aliases=("transformers.integrations.flash_attention._flash_attention_forward",),
        replacement="turbo_physai.optimizations.models.alpamayo2.compile_prepare.flash_metadata_wrapper",
    ),
    wrap(
        target="torch.nn.modules.sparse.Embedding.forward",
        replacement="turbo_physai.optimizations.models.alpamayo2.compile_prepare.parameter_forward_wrapper",
    ),
    wrap(
        target="torch.nn.modules.linear.Linear.forward",
        replacement="turbo_physai.optimizations.models.alpamayo2.compile_prepare.parameter_forward_wrapper",
    ),
    depends_on=("alpamayo2.flash_attention",),
)


GRAD_NORM_COMPILE = group(
    "alpamayo2.grad_norm_compile",
    wrap(
        target="deepspeed.runtime.zero.stage3.DeepSpeedZeroOptimizer_Stage3.get_grad_norm_direct",
        replacement="turbo_physai.optimizations.models.alpamayo2.compile_grad_norm.compile_grad_norm",
        runtime_condition="turbo_physai.optimizations.models.alpamayo2.compile_grad_norm.supports_grad_norm",
    ),
)
