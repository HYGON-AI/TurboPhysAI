# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Prepare optimizer offload independently of compile; default to full CPU offload."""

import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("source", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--ratio", type=float, default=1)
args = parser.parse_args()
if not 0 <= args.ratio <= 1:
    parser.error("--ratio must be between 0 and 1")

config = json.loads(args.source.read_text())
zero = config["zero_optimization"]
if args.ratio == 0:
    zero.pop("offload_optimizer", None)
else:
    zero["offload_optimizer"] = {
        "device": "cpu", "pin_memory": True, "ratio": args.ratio,
    }
args.output.write_text(json.dumps(config, indent=2) + "\n")
