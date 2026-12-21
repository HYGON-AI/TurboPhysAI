# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Select BF16 DeepSpeed gradient communication for BF16 training."""

from functools import wraps

from . import STAGE


def use_bf16_communication(self, mixed_precision):
    # Accelerate supplies its ROCm default inside set_mixed_precision.
    return STAGE == "2" or (mixed_precision == "bf16" and "communication_data_type" not in self.deepspeed_config)


def bf16_communication_wrapper(original, options):
    @wraps(original)
    def wrapped(self, mixed_precision):
        self.deepspeed_config["communication_data_type"] = "bf16"
        return original(self, mixed_precision)

    return wrapped
