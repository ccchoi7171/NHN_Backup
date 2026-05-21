#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="$ROOT/diffsynth:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
PRETRAINED_WAN_PATH="${PRETRAINED_WAN_PATH:-$ROOT/HRVO/checkpoints/Wan-AI/Wan2.1-T2V-1.3B}"
TRAIN_CSV="${TRAIN_CSV:-$ROOT/dataset/train.csv}"
VAL_CSV="${VAL_CSV:-$ROOT/dataset/validation.csv}"
DATASET_BASE_PATH="${DATASET_BASE_PATH:-$ROOT}"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT/output/hrvo_train}"
BATCH_SIZE="${BATCH_SIZE:-1}"
NUM_WORKERS="${NUM_WORKERS:-2}"
LR="${LR:-1e-4}"
MAX_STEPS="${MAX_STEPS:-1000}"
SAVE_INTERVAL="${SAVE_INTERVAL:-100}"
CANVAS_LAYERS="${CANVAS_LAYERS:-8,12,16,20}"
LF_MODE="${LF_MODE:-gaussian_sigma40}"
PROMPT_DROPOUT="${PROMPT_DROPOUT:-0.8}"
RESUME_ARGS=()
if [[ -n "${RESUME_FROM_CHECKPOINT:-}" ]]; then
  RESUME_ARGS+=(--resume_from_checkpoint "$RESUME_FROM_CHECKPOINT")
fi
PYTHON_BIN="${PYTHON_BIN:-python}"
exec "$PYTHON_BIN" -m torch.distributed.run --standalone --nproc_per_node=8 -m HRVO.train \
  --train_csv "$TRAIN_CSV" \
  --val_csv "$VAL_CSV" \
  --dataset_base_path "$DATASET_BASE_PATH" \
  --pretrained_wan_path "$PRETRAINED_WAN_PATH" \
  --output_dir "$OUTPUT_DIR" \
  --batch_size "$BATCH_SIZE" \
  --num_workers "$NUM_WORKERS" \
  --lr "$LR" \
  --max_steps "$MAX_STEPS" \
  --save_interval "$SAVE_INTERVAL" \
  --canvas_layers "$CANVAS_LAYERS" \
  --lf_mode "$LF_MODE" \
  --prompt_dropout "$PROMPT_DROPOUT" \
  "${RESUME_ARGS[@]}" \
  "$@"
