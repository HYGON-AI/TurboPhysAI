# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause
"""Shared StarVLA and Qwen3-VL groups."""
from turbo_physai import group, replace, wrap

_IMPL = "turbo_physai.optimizations.common.starvla."
_QWEN = "starVLA.model.modules.vlm.QWen3._QWen3_VL_Interface."
_VISION = "transformers.models.qwen3_vl.modeling_qwen3_vl.Qwen3VLVisionModel."
_TRAINER = "starVLA.training.train_starvla.VLATrainer."

# The trainer imports build_framework directly, so patch that alias too.
DETERMINISM = group(
    "starvla.reproducibility.determinism",
    wrap(
        target="starVLA.model.framework.base_framework.build_framework",
        aliases=("starVLA.training.train_starvla.build_framework",),
        replacement=_IMPL + "reproducibility.build_framework_wrapper",
    ),
)

FA2 = group(
    "starvla.attention.fa2",
    replace(target=_QWEN + "__init__", replacement=_IMPL + "attention.fa2_init"),
    compatibility_check=_IMPL + "checks.flash_attention_2",
)
ROTPOS = group(
    "starvla.vision.rotpos",
    replace(target=_VISION + "rot_pos_emb", replacement=_IMPL + "vision.rot_pos_emb"),
)
POSITION_CACHE = group(
    "starvla.vision.position_cache",
    replace(target=_VISION + "fast_pos_embed_interpolate",
            replacement=_IMPL + "vision.cached_fast_pos_embed_interpolate"),
)


def cpu_prefetch_group(group_id, train_replacement, *model_methods):
    """Install the producer, selected consumer and trainer as one Group."""
    return group(
        group_id,
        replace(target=_QWEN + "build_qwenvl_inputs", replacement=_IMPL + "inputs.build_qwenvl_inputs"),
        *model_methods,
        replace(target=_TRAINER + "train", replacement=train_replacement),
        replace(target=_TRAINER + "_train_step", replacement=_IMPL + "prefetch.train_step"),
    )
