# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause
from turbo_physai import replace
from turbo_physai.optimizations.common.starvla.catalog import cpu_prefetch_group

_IMPL = "turbo_physai.optimizations.models.starvla_oft."
_MODEL = "starVLA.model.framework.VLM4A.QwenOFT.Qwenvl_OFT."

CPU_PREFETCH = cpu_prefetch_group(
    "starvla.oft.cpu_prefetch",
    _IMPL + "prefetch.train",
    replace(target=_MODEL + "forward", replacement=_IMPL + "prefetch.oft_forward"),
)
