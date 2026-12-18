# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause
"""Set deterministic execution and seed model construction for accuracy runs."""

from functools import wraps


def build_framework_wrapper(original, _options):
    @wraps(original)
    def build_framework(cfg):
        import torch
        from accelerate.utils import set_seed

        # StarVLA seeds each rank in prepare_training(), after building the
        # action head. Model construction needs the same seed on every rank.
        set_seed(int(cfg.get("seed", 42)))
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")

        # These flags govern PyTorch SDPA. The StarVLA configuration still
        # selects the model's attention implementation.
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
            torch.backends.cuda.enable_cudnn_sdp(False)
        return original(cfg)

    return build_framework
