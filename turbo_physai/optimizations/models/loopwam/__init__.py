# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""LoopWAM model-specific HCU optimizations (loaded through the Catalog)."""

import os


def compile_enabled(options):
    return options.get("compile", False) and os.getenv("TURBO_PHYSAI_DISABLE_TORCH_COMPILE") != "1"
