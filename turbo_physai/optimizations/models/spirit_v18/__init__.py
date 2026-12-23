"""spirit_v18 optimization package."""

import os


def torch_compile_disabled() -> bool:
    return os.getenv("TURBO_PHYSAI_DISABLE_TORCH_COMPILE", "0") == "1"
