# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Alpamayo 2 stage2 optimization declarations."""

from turbo_physai.engine.definitions import group, replace, wrap


DATALOADER_PADDING_CROP = group(
    "alpamayo2.stage2.padding_crop",
    wrap(
        target="alpamayo2_sft.trainer.Alpamayo2SuperTrainer.get_train_dataloader",
        replacement="turbo_physai.optimizations.models.alpamayo2.stage2.padding_crop.train_dataloader_wrapper",
    ),
)


FLASH_ATTENTION = group(
    "alpamayo2.stage2.flash_attention",
    wrap(
        target="alpamayo2_sft.models.trainable_alpamayo2_super.TrainableAlpamayo2Super.__init__",
        replacement="turbo_physai.optimizations.models.alpamayo2.stage2.flash_attention.flash_attention_wrapper",
    ),
)


BF16_COMMUNICATION = group(
    "alpamayo2.stage2.bf16_communication",
    wrap(
        target="accelerate.utils.dataclasses.DeepSpeedPlugin.set_mixed_precision",
        replacement="turbo_physai.optimizations.models.alpamayo2.stage2.bf16_communication.bf16_communication_wrapper",
    ),
)


EXPERT_SKIP_LM_HEAD = group(
    "alpamayo2.stage2.expert_skip_lm_head",
    wrap(
        target="alpamayo2_sft.models.trainable_alpamayo2_super.TrainableAlpamayo2Super.forward",
        replacement="turbo_physai.optimizations.models.alpamayo2.stage2.expert_skip_lm_head.expert_forward_wrapper",
    ),
)


ZERO3_MODULE_COMPILE = group(
    "alpamayo2.stage2.zero3_module_compile",
    wrap(
        target='deepspeed.compile.patch_fake_tensor.patch_fake_tensor',
        replacement='turbo_physai.optimizations.models.alpamayo2.stage2.compile_compat.activate_fake_compat_wrapper',
        aliases=('deepspeed.compile.init_z3.patch_fake_tensor',),
    ),
    wrap(
        target='torch._dynamo.variables.builder.wrap_to_fake_tensor_and_record',
        replacement='turbo_physai.optimizations.models.alpamayo2.stage2.compile_compat.fake_record_wrapper',
        runtime_condition='turbo_physai.optimizations.models.alpamayo2.stage2.compile_compat.fake_tensor_condition',
    ),
    wrap(
        target='torch._dynamo.guards.GuardBuilder.TENSOR_MATCH',
        replacement='turbo_physai.optimizations.models.alpamayo2.stage2.compile_compat.tensor_match_wrapper',
        runtime_condition='turbo_physai.optimizations.models.alpamayo2.stage2.compile_compat.tensor_match_condition',
    ),
    wrap(
        target='torch._subclasses.fake_tensor.FakeTensorMode.from_tensor',
        replacement='turbo_physai.optimizations.models.alpamayo2.stage2.compile_compat.fake_from_tensor_wrapper',
        runtime_condition='turbo_physai.optimizations.models.alpamayo2.stage2.compile_compat.fake_tensor_condition',
    ),
    wrap(
        target='deepspeed.compile.list_schedule.get_node_requirements',
        replacement='turbo_physai.optimizations.models.alpamayo2.stage2.compile_compat.node_requirements_wrapper',
    ),
    wrap(
        target='torch._inductor.codegen.triton.TritonKernel.codegen_kernel',
        replacement='turbo_physai.optimizations.models.alpamayo2.stage2.compile_main.reduction_codegen_wrapper',
        runtime_condition='turbo_physai.optimizations.models.alpamayo2.stage2.compile_main.reduction_codegen_condition',
    ),
    wrap(
        target='deepspeed.compile.init_z3._allow_dynamo_dynamic_parameter_shapes_for_z3',
        replacement='turbo_physai.optimizations.models.alpamayo2.stage2.compile_main.static_parameter_wrapper',
    ),
    wrap(
        target='deepspeed.runtime.config.DeepSpeedConfig.__init__',
        replacement='turbo_physai.optimizations.models.alpamayo2.stage2.compile_main.config_wrapper',
    ),
    wrap(
        target='accelerate.accelerator.Accelerator._prepare_deepspeed',
        replacement='turbo_physai.optimizations.models.alpamayo2.stage2.compile_main.prepare_wrapper',
    ),
    wrap(
        target='alpamayo2_sft.models.trainable_alpamayo2_super.TrainableAlpamayo2Super.compile',
        replacement='turbo_physai.optimizations.models.alpamayo2.stage2.compile_main.root_compile_wrapper',
    ),
    wrap(
        target='deepspeed.runtime.engine.DeepSpeedEngine.forward',
        replacement='turbo_physai.optimizations.models.alpamayo2.stage2.compile_main.forward_wrapper',
        runtime_condition='turbo_physai.optimizations.models.alpamayo2.stage2.compile_main.engine_condition',
    ),
    wrap(
        target='deepspeed.runtime.engine.DeepSpeedEngine.step',
        replacement='turbo_physai.optimizations.models.alpamayo2.stage2.compile_main.step_wrapper',
        runtime_condition='turbo_physai.optimizations.models.alpamayo2.stage2.compile_main.engine_condition',
    ),
    wrap(
        target='transformers.models.qwen3_vl.modeling_qwen3_vl.Qwen3VLVisionModel.forward',
        replacement='turbo_physai.optimizations.models.alpamayo2.stage2.compile_prepare.vision_forward_wrapper',
        runtime_condition='turbo_physai.optimizations.models.alpamayo2.stage2.compile_prepare.vision_condition',
    ),
    wrap(
        target='transformers.models.qwen3_vl.modeling_qwen3_vl.Qwen3VLTextModel.forward',
        replacement='turbo_physai.optimizations.models.alpamayo2.stage2.compile_prepare.text_forward_wrapper',
        runtime_condition='turbo_physai.optimizations.models.alpamayo2.stage2.compile_prepare.text_condition',
    ),
    wrap(
        target='transformers.modeling_flash_attention_utils.lazy_import_flash_attention',
        replacement='turbo_physai.optimizations.models.alpamayo2.stage2.compile_prepare.flash_import_wrapper',
        runtime_condition='turbo_physai.optimizations.models.alpamayo2.stage2.compile_prepare.flash_import_condition',
    ),
    wrap(
        target='transformers.modeling_flash_attention_utils._flash_attention_forward',
        replacement='turbo_physai.optimizations.models.alpamayo2.stage2.compile_prepare.flash_metadata_wrapper',
        runtime_condition='turbo_physai.optimizations.models.alpamayo2.stage2.compile_prepare.flash_metadata_condition',
        aliases=('transformers.integrations.flash_attention._flash_attention_forward',),
    ),
    wrap(
        target='torch.nn.modules.sparse.Embedding.forward',
        replacement='turbo_physai.optimizations.models.alpamayo2.stage2.compile_prepare.parameter_forward_wrapper',
        runtime_condition='turbo_physai.optimizations.models.alpamayo2.stage2.compile_prepare.parameter_condition',
    ),
    wrap(
        target='torch.nn.modules.linear.Linear.forward',
        replacement='turbo_physai.optimizations.models.alpamayo2.stage2.compile_prepare.parameter_forward_wrapper',
        runtime_condition='turbo_physai.optimizations.models.alpamayo2.stage2.compile_prepare.parameter_condition',
    ),
    wrap(
        target='transformers.models.qwen3_vl.modeling_qwen3_vl.Qwen3VLTextModel._deepstack_process',
        replacement='turbo_physai.optimizations.models.alpamayo2.stage2.compile_prepare.deepstack_wrapper',
        runtime_condition='turbo_physai.optimizations.models.alpamayo2.stage2.compile_prepare.text_condition',
    ),
    depends_on=("alpamayo2.stage2.flash_attention",),
)


COMPILE_CACHE = group(
    "alpamayo2.stage2.compile_cache",
    wrap(
        target="deepspeed.runtime.engine.DeepSpeedEngine.register_compile_pass",
        replacement="turbo_physai.optimizations.models.alpamayo2.stage2.compile_cache.registration_wrapper",
        runtime_condition="turbo_physai.optimizations.models.alpamayo2.stage2.compile_cache.registration_condition",
    ),
    wrap(
        target="deepspeed.compile.backend.run_opt_passes",
        replacement="turbo_physai.optimizations.models.alpamayo2.stage2.compile_cache.pass_wrapper",
        runtime_condition="turbo_physai.optimizations.models.alpamayo2.stage2.compile_cache.pass_condition",
    ),
    wrap(
        target="deepspeed.compile.passes.zero3_compile.add_z3_gather_release",
        replacement="turbo_physai.optimizations.models.alpamayo2.stage2.compile_cache.gather_wrapper",
        runtime_condition="turbo_physai.optimizations.models.alpamayo2.stage2.compile_cache.gather_condition",
    ),
    depends_on=("alpamayo2.stage2.zero3_module_compile",),
)


FUSED_ROPE = group(
    "alpamayo2.stage2.fused_rope",
    replace(
        target="transformers.models.qwen3_vl.modeling_qwen3_vl.apply_rotary_pos_emb",
        replacement="turbo_physai.optimizations.models.alpamayo2.stage2.fused_rope.apply_rotary_pos_emb",
        runtime_condition="turbo_physai.optimizations.models.alpamayo2.stage2.fused_rope.supports_rope",
    ),
)


KV_PACING = group(
    "alpamayo2.stage2.kv_pacing",
    wrap(
        target="deepspeed.compile.inductor.patch_compiler",
        replacement="turbo_physai.optimizations.models.alpamayo2.stage2.kv_pacing.compiler_wrapper",
        runtime_condition="turbo_physai.optimizations.models.alpamayo2.stage2.kv_pacing.zero3_condition",
    ),
    depends_on=("alpamayo2.stage2.zero3_module_compile",),
)
