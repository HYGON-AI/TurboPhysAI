# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Keep Turbo bootstrap output out of py-cpuinfo's JSON helper."""

import os
from functools import wraps


def cpu_info_wrapper(original, options):
    @wraps(original)
    def wrapped(*args, **kwargs):
        # CPUAdam queries py-cpuinfo even when model compilation is disabled.
        previous = os.environ.get("TURBO_PHYSAI_BOOTSTRAP")
        os.environ["TURBO_PHYSAI_BOOTSTRAP"] = "0"
        try:
            return original(*args, **kwargs)
        finally:
            if previous is None:
                os.environ.pop("TURBO_PHYSAI_BOOTSTRAP", None)
            else:
                os.environ["TURBO_PHYSAI_BOOTSTRAP"] = previous
    return wrapped
