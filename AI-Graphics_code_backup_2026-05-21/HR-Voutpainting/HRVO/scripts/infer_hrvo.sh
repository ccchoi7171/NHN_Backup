#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="$ROOT/diffsynth:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
INPUT_VIDEO="${INPUT_VIDEO:-$ROOT/dataset/test/WRltPkM5tic_216_0to109.mp4}"
PROMPT="${PROMPT:-}"
VACE_MODEL_PATH="${VACE_MODEL_PATH:-$ROOT/HRVO/checkpoints/Wan-AI/Wan2.1-VACE-1.3B}"
WAN_MODEL_PATH="${WAN_MODEL_PATH:-$ROOT/HRVO/checkpoints/Wan-AI/Wan2.1-T2V-1.3B}"
CAA_CHECKPOINT="${CAA_CHECKPOINT:-}"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT/output/hrvo_final_infer}"
FINAL_WIDTH="${FINAL_WIDTH:-1920}"
FINAL_HEIGHT="${FINAL_HEIGHT:-1080}"
TILE_SIZE="${TILE_SIZE:-512}"
TILE_OVERLAP="${TILE_OVERLAP:-128}"
NUM_ROUNDS="${NUM_ROUNDS:-1}"
LF_MODE="${LF_MODE:-gaussian_sigma40}"
STEPS="${STEPS:-30}"
GUIDANCE_SCALE="${GUIDANCE_SCALE:-5.0}"
TEXT_STRENGTH="${TEXT_STRENGTH:-0.2}"
TEMPORAL_CHUNK_SIZE="${TEMPORAL_CHUNK_SIZE:-17}"
SEED="${SEED:-1}"
PYTHON_BIN="${PYTHON_BIN:-python}"
ARGS=(
  --input_video "$INPUT_VIDEO"
  --vace_model_path "$VACE_MODEL_PATH"
  --wan_model_path "$WAN_MODEL_PATH"
  --output_dir "$OUTPUT_DIR"
  --final_width "$FINAL_WIDTH"
  --final_height "$FINAL_HEIGHT"
  --tile_size "$TILE_SIZE"
  --tile_overlap "$TILE_OVERLAP"
  --num_rounds "$NUM_ROUNDS"
  --lf_mode "$LF_MODE"
  --num_inference_steps "$STEPS"
  --guidance_scale "$GUIDANCE_SCALE"
  --text_strength "$TEXT_STRENGTH"
  --temporal_chunk_size "$TEMPORAL_CHUNK_SIZE"
  --seed "$SEED"
)
if [[ -n "$PROMPT" ]]; then
  ARGS+=(--prompt "$PROMPT")
fi
if [[ -n "$CAA_CHECKPOINT" ]]; then
  ARGS+=(--caa_checkpoint "$CAA_CHECKPOINT")
fi
exec "$PYTHON_BIN" -m HRVO.infer "${ARGS[@]}" "$@"
