#!/usr/bin/env bash
set -euo pipefail

export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-8}"

# Resolve relative paths before switching to the Spirit source directory.
SPIRIT_ROOT="${SPIRIT_ROOT:-/workspace/spirit-v1.8}"
CHECKPOINT_ROOT="$(realpath -m -- "${CHECKPOINT_ROOT:-/workspace/checkpoints/Spirit-v1.8-Franka}")"
DATASET_ROOT="$(realpath -m -- "${DATASET_ROOT:-/workspace/datasets/droid_100_spirit_franka}")"
OUTPUT_ROOT="$(realpath -m -- "${OUTPUT_ROOT:-/workspace/outputs/Spirit-v1.8-Franka-turbo}")"

cd -- "$SPIRIT_ROOT"
output="$OUTPUT_ROOT/train-${NPROC_PER_NODE}card-$(date +%Y%m%d-%H%M%S)"

mkdir -p -- "$OUTPUT_ROOT"
mkdir -- "$output"
echo "Run directory: $output"

turbo-physai run \
    --model spirit_v18 \
    --log-report \
    python -m torch.distributed.run \
    --standalone \
    --nproc_per_node="$NPROC_PER_NODE" \
    -m training.train \
    --config training/config/spirit-v1.8-franka.json \
    --checkpoint "$CHECKPOINT_ROOT" \
    --dataset "$DATASET_ROOT" \
    --output "$output/checkpoints" \
    "$@" 2>&1 | tee "$output/train.log"
