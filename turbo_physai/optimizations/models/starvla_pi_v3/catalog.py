# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause
from turbo_physai import group, replace, wrap
from turbo_physai.optimizations.common.starvla.catalog import cpu_prefetch_group

_IMPL = "turbo_physai.optimizations.models.starvla_pi_v3."
_MODEL = "starVLA.model.framework.VLM4A.QwenPI_v3.Qwen_PI_v3."

CPU_PREFETCH = cpu_prefetch_group(
    "starvla.pi.cpu_prefetch",
    _IMPL + "prefetch.train",
    replace(target=_MODEL + "forward", replacement=_IMPL + "prefetch.pi_forward"),
    replace(target=_MODEL + "_encode_vl_hidden_states", replacement=_IMPL + "prefetch.pi_encode"),
)

PI_ADALN = group(
    "starvla.pi.adaln_compile",
    wrap(target=_MODEL + "__init__", replacement=_IMPL + "compile.pi_init_wrapper"),
)
