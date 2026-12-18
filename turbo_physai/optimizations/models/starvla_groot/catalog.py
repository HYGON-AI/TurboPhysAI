# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause
from turbo_physai import replace
from turbo_physai.optimizations.common.starvla.catalog import cpu_prefetch_group

_IMPL = "turbo_physai.optimizations.models.starvla_groot."
_MODEL = "starVLA.model.framework.VLM4A.QwenGR00T.Qwen_GR00T."

CPU_PREFETCH = cpu_prefetch_group(
    "starvla.groot.cpu_prefetch",
    _IMPL + "prefetch.train",
    replace(target=_MODEL + "forward", replacement=_IMPL + "prefetch.groot_forward"),
)
