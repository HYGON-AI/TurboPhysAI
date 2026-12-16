# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Keep native VAE pointwise producers in the convolution's physical layout."""

from turbo_physai.optimizations.common.pytorch.memory_format import (
    to_channels_last_3d_compiled as channels_last,
    validate_compile_channels_last as validate,
)

__all__ = ["channels_last", "validate"]
