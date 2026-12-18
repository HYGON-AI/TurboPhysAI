# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause
"""PI-only AdaLN compilation. Factory construction does not compile or mutate."""
from functools import wraps
import os


def pi_init_wrapper(original, options):
    if os.getenv("TURBO_PHYSAI_DISABLE_TORCH_COMPILE", "0") == "1":
        return original
    unknown = set(options) - {"mode"}
    if unknown:
        raise ValueError(f"Unknown PI AdaLN options: {sorted(unknown)}")
    mode = options.get("mode", "default")

    @wraps(original)
    def compiled_pi_init(self, *args, **kwargs):
        original(self, *args, **kwargs)
        blocks = self.action_model.model.transformer_blocks
        if not blocks:
            raise RuntimeError("PI AdaLN compilation found no transformer blocks")
        for block in blocks:
            block.norm1.compile(backend="inductor", mode=mode, fullgraph=False, dynamic=False)
    return compiled_pi_init
