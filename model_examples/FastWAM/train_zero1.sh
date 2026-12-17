#!/usr/bin/env bash
# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause
set -euo pipefail

# Run from the upstream FastWAM checkout. Keep model files read-only.
example_dir="$(cd "$(dirname "$0")" && pwd)"
nproc="${1:?Usage: train_zero1.sh NPROC [hydra overrides]}"
shift
task=libero_uncond_2cam224_1e-4
overrides=()
for arg in "$@"; do
  case "$arg" in
    task=*) task="${arg#task=}" ;;
    vae_encode_batch_size=*|async_param_allgather=*|profiler_active_steps=*) overrides+=("++$arg") ;;
    *) overrides+=("$arg") ;;
  esac
done
output="./runs/${task##*/}/$(date +%Y-%m-%d_%H-%M-%S)"
mkdir -p "$output"
export PYTHONPATH="$example_dir/../..:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
async=false
if [[ "$task" == libero_uncond_2cam224_1e-4 ]]; then async=true; fi

python -m turbo_physai.cli run --model fastwam --log-report \
  python -m accelerate.commands.launch \
    --num_processes "$nproc" --num_machines 1 --use_deepspeed \
    --deepspeed_config_file "$example_dir/configs/ds_zero1_config.json" \
    --mixed_precision bf16 --dynamo_backend no \
    scripts/train.py "task=$task" "output_dir=$output" "wandb.name=$task" \
    "++async_param_allgather=$async" ++vae_encode_batch_size=16 ++profiler_active_steps=0 \
    model.action_scheduler.train_shift=5.0 model.action_scheduler.infer_shift=5.0 \
    "${overrides[@]}" 2>&1 | tee "$output/train.log"
