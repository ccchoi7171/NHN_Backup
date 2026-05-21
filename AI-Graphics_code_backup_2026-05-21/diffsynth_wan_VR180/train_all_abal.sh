#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Keep every training/runtime condition identical to stereo_train_all.sh,
# including the "NUM_FRAMES as max length" behavior, but isolate the
# ablation run identity and input metadata.
export RUN_NAME="${RUN_NAME:-wan21-vr180-stereo-cache-abal-lr5e5-mb12-step1500}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-$ROOT/models/wan21_vr180_stereo_cache_abal}"
export OUTPUT_PATH="${OUTPUT_PATH:-$OUTPUT_ROOT/$RUN_NAME}"
export WANDB_RUN_NAME="${WANDB_RUN_NAME:-$RUN_NAME}"
export TRAIN_METADATA_PATH="${TRAIN_METADATA_PATH:-$ROOT/train_abal.csv}"

exec "$ROOT/stereo_train_all.sh" "$@"
