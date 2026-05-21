#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
UCPE_ROOT="${UCPE_ROOT:-/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/UCPE_VR180}"
VR180_ENV_SH="${VR180_ENV_SH:-$REPO_ROOT/local/vr180/env.sh}"

DATA_ROOT="${DATA_ROOT:-/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/datasets}"
EXPECTED_TRAIN_CACHE="$DATA_ROOT/cache/cache-Wan2.1-T2V-1.3B-resize512-train"
EXPECTED_VAL_CACHE="$DATA_ROOT/cache/cache-Wan2.1-T2V-1.3B-resize512-val"
EXPECTED_TEST_CACHE="$DATA_ROOT/cache/cache-Wan2.1-T2V-1.3B-resize512-test"
TRAIN_CACHE="${TRAIN_CACHE:-$EXPECTED_TRAIN_CACHE}"
VAL_CACHE="${VAL_CACHE:-$EXPECTED_VAL_CACHE}"
TEST_CACHE="${TEST_CACHE:-$EXPECTED_TEST_CACHE}"
METADATA_CSV="${METADATA_CSV:-$DATA_ROOT/metadata/train_val_test.csv}"

MODEL_ID="${MODEL_ID:-Wan-AI/Wan2.1-T2V-1.3B}"
SPATIAL_MODE="${SPATIAL_MODE:-resize}"
SPATIAL_SIZE="${SPATIAL_SIZE:-512}"
TARGET_EYE="${TARGET_EYE:-right}"

NUM_DEVICES="${NUM_DEVICES:-8}"
NUM_WORKERS="${NUM_WORKERS:-4}"
BATCH_SIZE="${BATCH_SIZE:-1}"
ACCUMULATE_GRAD_BATCHES="${ACCUMULATE_GRAD_BATCHES:-1}"
LEARNING_RATE="${LEARNING_RATE:-1e-4}"
MAX_EPOCHS="${MAX_EPOCHS:-10}"
LIMIT_TRAIN_BATCHES="${LIMIT_TRAIN_BATCHES:-1000}"
LIMIT_VAL_BATCHES="${LIMIT_VAL_BATCHES:-1}"
VAL_CHECK_INTERVAL="${VAL_CHECK_INTERVAL:-250}"
PRECISION="${PRECISION:-bf16-true}"
STRATEGY="${STRATEGY:-deepspeed_stage_1}"

WANDB_MODE="${WANDB_MODE:-offline}"
WANDB_PROJECT="${WANDB_PROJECT:-UCPE_VR180}"
WANDB_NAME="${WANDB_NAME:-wan21-vr180-cache-resize512}"

INIT_CKPT_PATH="${INIT_CKPT_PATH:-}"
RESUME_CKPT_PATH="${RESUME_CKPT_PATH:-}"
CHECKPOINT_EVERY_N_TRAIN_STEPS="${CHECKPOINT_EVERY_N_TRAIN_STEPS:-0}"

MODE="${1:-fit}"
if [[ $# -gt 0 ]]; then
  shift
fi

usage() {
  cat <<USAGE
Usage:
  $(basename "$0") fit [extra LightningCLI args...]
  $(basename "$0") validate-val [extra LightningCLI args...]
  $(basename "$0") validate-test [extra LightningCLI args...]
  $(basename "$0") print-config [extra LightningCLI args...]

Default dataset/cache mapping:
  train -> $TRAIN_CACHE
  val   -> $VAL_CACHE
  test  -> $TEST_CACHE

Notes:
  - This launcher uses the VR180 stereo cache-compatible DiffSynth training path:
      $UCPE_ROOT/src/main_vr180.py
  - Your cache format (left_input_latents/right_input_latents/context/stereo_strength)
    is NOT compatible with the vanilla Wan LoRA example trainer as-is.
  - fit uses train cache + val cache.
  - validate-test reuses the validation dataloader with val_split=test.

Common overrides:
  NUM_DEVICES=8 BATCH_SIZE=1 NUM_WORKERS=4 WANDB_MODE=offline
  LEARNING_RATE=1e-4 MAX_EPOCHS=10 LIMIT_TRAIN_BATCHES=1000
  RESUME_CKPT_PATH=/path/to/last.ckpt
USAGE
}

require_path() {
  local path="$1"
  if [[ ! -e "$path" ]]; then
    echo "[run_wan21_vr180_cache] missing required path: $path" >&2
    exit 1
  fi
}

require_path "$VR180_ENV_SH"
require_path "$UCPE_ROOT/src/main_vr180.py"
require_path "$METADATA_CSV"
require_path "$TRAIN_CACHE"
require_path "$VAL_CACHE"
require_path "$TEST_CACHE"

if [[ "$TRAIN_CACHE" != "$EXPECTED_TRAIN_CACHE" || "$VAL_CACHE" != "$EXPECTED_VAL_CACHE" || "$TEST_CACHE" != "$EXPECTED_TEST_CACHE" ]]; then
  echo "[run_wan21_vr180_cache] trainer resolves caches from DATA_ROOT automatically." >&2
  echo "[run_wan21_vr180_cache] set DATA_ROOT so these canonical paths exist:" >&2
  echo "  train: $EXPECTED_TRAIN_CACHE" >&2
  echo "  val  : $EXPECTED_VAL_CACHE" >&2
  echo "  test : $EXPECTED_TEST_CACHE" >&2
  echo "[run_wan21_vr180_cache] current overrides differ from canonical cache locations." >&2
  exit 2
fi

# shellcheck disable=SC1090
source "$VR180_ENV_SH"

export WANDB_MODE WANDB_PROJECT WANDB_NAME
export TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1

cd "$UCPE_ROOT"

SUBCOMMAND="fit"
VAL_SPLIT="val"
LOCAL_LIMIT_VAL_BATCHES="$LIMIT_VAL_BATCHES"
EXTRA_ARGS=("$@")

case "$MODE" in
  fit)
    SUBCOMMAND="fit"
    VAL_SPLIT="val"
    ;;
  validate-val)
    SUBCOMMAND="validate"
    VAL_SPLIT="val"
    LOCAL_LIMIT_VAL_BATCHES="1.0"
    ;;
  validate-test)
    SUBCOMMAND="validate"
    VAL_SPLIT="test"
    LOCAL_LIMIT_VAL_BATCHES="1.0"
    ;;
  print-config)
    SUBCOMMAND="fit"
    VAL_SPLIT="val"
    EXTRA_ARGS=(--print_config "${EXTRA_ARGS[@]}")
    ;;
  -h|--help|help)
    usage
    exit 0
    ;;
  *)
    echo "[run_wan21_vr180_cache] unknown mode: $MODE" >&2
    usage >&2
    exit 2
    ;;
esac

CMD=(
  python src/main_vr180.py "$SUBCOMMAND"
  --model.model_id="$MODEL_ID"
  --model.target_eye="$TARGET_EYE"
  --model.learning_rate="$LEARNING_RATE"
  --data.data_root="$DATA_ROOT"
  --data.spatial_mode="$SPATIAL_MODE"
  --data.spatial_size="$SPATIAL_SIZE"
  --data.batch_size="$BATCH_SIZE"
  --data.num_workers="$NUM_WORKERS"
  --data.val_split="$VAL_SPLIT"
  --trainer.devices="$NUM_DEVICES"
  --trainer.strategy="$STRATEGY"
  --trainer.precision="$PRECISION"
  --trainer.max_epochs="$MAX_EPOCHS"
  --trainer.limit_train_batches="$LIMIT_TRAIN_BATCHES"
  --trainer.limit_val_batches="$LOCAL_LIMIT_VAL_BATCHES"
  --trainer.val_check_interval="$VAL_CHECK_INTERVAL"
  --trainer.accumulate_grad_batches="$ACCUMULATE_GRAD_BATCHES"
)

if [[ -n "$INIT_CKPT_PATH" ]]; then
  CMD+=(--model.ckpt_path="$INIT_CKPT_PATH")
fi

if [[ -n "$RESUME_CKPT_PATH" ]]; then
  CMD+=(--ckpt_path="$RESUME_CKPT_PATH")
fi

if [[ "$CHECKPOINT_EVERY_N_TRAIN_STEPS" != "0" ]]; then
  CMD+=(--checkpoint.every_n_train_steps="$CHECKPOINT_EVERY_N_TRAIN_STEPS")
fi

CMD+=("${EXTRA_ARGS[@]}")

echo "[run_wan21_vr180_cache] mode           : $MODE"
echo "[run_wan21_vr180_cache] ucpe root      : $UCPE_ROOT"
echo "[run_wan21_vr180_cache] data root      : $DATA_ROOT"
echo "[run_wan21_vr180_cache] train cache    : $TRAIN_CACHE"
echo "[run_wan21_vr180_cache] val cache      : $VAL_CACHE"
echo "[run_wan21_vr180_cache] test cache     : $TEST_CACHE"
echo "[run_wan21_vr180_cache] metadata csv   : $METADATA_CSV"
echo "[run_wan21_vr180_cache] model id       : $MODEL_ID"
echo "[run_wan21_vr180_cache] devices        : $NUM_DEVICES"
echo "[run_wan21_vr180_cache] batch size     : $BATCH_SIZE"
echo "[run_wan21_vr180_cache] lr             : $LEARNING_RATE"
echo "[run_wan21_vr180_cache] wandb mode     : $WANDB_MODE"
echo "[run_wan21_vr180_cache] command        : ${CMD[*]}"

exec "${CMD[@]}"
