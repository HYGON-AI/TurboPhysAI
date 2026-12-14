# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Eight-device LIBERO training, using the upstream dataset and policy settings."""

import os
import runpy

_base_config = runpy.run_path("configs/posttrain/examples/libero.py")
data = _base_config["data"]
data_loader = _base_config["data_loader"]
pipeline = _base_config["pipeline"]
trainer_cfg = _base_config["trainer_cfg"]
infer_cfg = _base_config["infer_cfg"]

micro_batch = int(os.environ.get("KAIROS_MICRO_BATCH", "2"))
grad_accum = int(os.environ.get("KAIROS_GRAD_ACCUM", "4"))
data_loader["train"]["batch_size"] = micro_batch
trainer_cfg.update(
    overide_train_micro_batch_size_per_gpu=micro_batch,
    gradient_accumulation_steps=grad_accum,
    max_steps=int(os.environ.get("KAIROS_MAX_STEPS", "15000")),
)
del _base_config
