"""Spirit v1.8 optimization declarations."""

from turbo_physai import group, replace, wrap


PATCH_CONV = group(
    "spirit_v18.channels_last_patch_conv",
    replace(
        target="transformers.models.qwen3_vl.modeling_qwen3_vl.Qwen3VLVisionPatchEmbed.forward",
        replacement="turbo_physai.optimizations.models.spirit_v18.patch_conv.forward",
        runtime_condition="turbo_physai.optimizations.models.spirit_v18.patch_conv.supports_patch_conv",
    ),
)


JOINT_CHECKPOINT = group(
    "spirit_v18.skip_joint_checkpoint",
    replace(
        target="model.modeling_spirit.SpiritPolicy.velocity",
        replacement="turbo_physai.optimizations.models.spirit_v18.gradient_checkpoint.velocity",
        runtime_condition="turbo_physai.optimizations.models.spirit_v18.gradient_checkpoint.use_joint_activations",
    ),
)


VISION_POSITION = group(
    "spirit_v18.vision_position_cache",
    wrap(
        target="model.modeling_spirit.SpiritPolicy.__call__",
        replacement="turbo_physai.optimizations.models.spirit_v18.vision_position.wrap_policy_call",
    ),
    wrap(
        target="transformers.models.qwen3_vl.modeling_qwen3_vl.Qwen3VLVisionModel.fast_pos_embed_interpolate",
        replacement="turbo_physai.optimizations.models.spirit_v18.vision_position.wrap_interpolate",
    ),
    wrap(
        target="transformers.models.qwen3_vl.modeling_qwen3_vl.Qwen3VLVisionModel.rot_pos_emb",
        replacement="turbo_physai.optimizations.models.spirit_v18.vision_position.wrap_rotary",
    ),
)


VISION_COMPILE = group(
    "spirit_v18.vision_compile",
    wrap(
        target="transformers.models.qwen3_vl.modeling_qwen3_vl.Qwen3VLVisionModel.forward",
        replacement="turbo_physai.optimizations.models.spirit_v18.vision_compile.wrap_visual",
    ),
    wrap(
        target="transformers.models.qwen3_vl.modeling_qwen3_vl.Qwen3VLVisionBlock.forward",
        replacement="turbo_physai.optimizations.models.spirit_v18.vision_compile.wrap_block",
    ),
    wrap(
        target="transformers.models.qwen3_vl.modeling_qwen3_vl.Qwen3VLVisionAttention.forward",
        replacement="turbo_physai.optimizations.models.spirit_v18.vision_compile.wrap_attention",
    ),
    depends_on=("spirit_v18.vision_position_cache",),
)


LOCAL_ADAMW = group(
    "spirit_v18.local_adamw",
    replace(
        target="training.distributed.make_optimizer",
        replacement="turbo_physai.optimizations.models.spirit_v18.local_adamw.make_optimizer",
        runtime_condition="turbo_physai.optimizations.models.spirit_v18.local_adamw.use_fsdp2",
    ),
)


EXPERT_COMPILE = group(
    "spirit_v18.expert_compile",
    replace(
        target="model.modeling_spirit.ExpertLayer.forward",
        replacement="turbo_physai.optimizations.models.spirit_v18.expert_compile.packed_forward",
        runtime_condition="turbo_physai.optimizations.models.spirit_v18.expert_compile.use_packed_forward",
    ),
    replace(
        target="model.packed_training.PackedAttention.joint",
        replacement="turbo_physai.optimizations.models.spirit_v18.expert_compile.packed_joint",
        runtime_condition="turbo_physai.optimizations.models.spirit_v18.expert_compile.no_state_tokens",
    ),
    wrap(
        target="model.modeling_spirit.ExpertLayer.project",
        replacement="turbo_physai.optimizations.models.spirit_v18.expert_compile.compile_branch",
        runtime_condition="turbo_physai.optimizations.models.spirit_v18.expert_compile.use_compiled_project",
    ),
    wrap(
        target="model.modeling_spirit.ExpertLayer.finish",
        replacement="turbo_physai.optimizations.models.spirit_v18.expert_compile.compile_branch",
        runtime_condition="turbo_physai.optimizations.models.spirit_v18.expert_compile.use_compiled_finish",
    ),
)


TIMESTEP_MODULATION = group(
    "spirit_v18.timestep_modulation",
    replace(
        target="model.modeling_spirit.AdaRMSNorm.forward",
        replacement="turbo_physai.optimizations.models.spirit_v18.timestep_modulation.ada_rms_norm_forward",
    ),
    replace(
        target="model.modeling_spirit.ActionExpert.finish",
        replacement="turbo_physai.optimizations.models.spirit_v18.timestep_modulation.action_expert_finish",
    ),
)
