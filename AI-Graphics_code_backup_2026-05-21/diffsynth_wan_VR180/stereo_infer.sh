#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$ROOT/local/vr180/env.sh"
cd "$ROOT"

MODE="${1:-infer}"
if [[ $# -gt 0 ]]; then
  shift
fi

# -----------------------------------------------------------------------------
# Checkpoint / model source
# -----------------------------------------------------------------------------
TRAIN_RUN_DIR="${TRAIN_RUN_DIR:-$ROOT/models/wan21_vr180_stereo_cache/wan21-vr180-stereo-cache161to81-lr5e5-mb12}"
CHECKPOINT_STEP="${CHECKPOINT_STEP:-900}"
LORA_PATH="${LORA_PATH:-$TRAIN_RUN_DIR/step-${CHECKPOINT_STEP}.safetensors}"

LOCAL_WAN21_MODEL_ROOT="${LOCAL_WAN21_MODEL_ROOT:-/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/UCPE_VR180/models/Wan-AI/Wan2.1-T2V-1.3B}"
TOKENIZER_PATH="${TOKENIZER_PATH:-$LOCAL_WAN21_MODEL_ROOT/google/umt5-xxl}"

# -----------------------------------------------------------------------------
# Prompt source / output
# -----------------------------------------------------------------------------
CAPTION_DIR="${CAPTION_DIR:-/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/datasets/caption/161frames}"
NUM_EXAMPLES="${NUM_EXAMPLES:-5}"
START_INDEX="${START_INDEX:-0}"
RUN_NAME="${RUN_NAME:-wan21-vr180-stereo-cache161to81-step${CHECKPOINT_STEP}-infer5}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$ROOT/infer_output}"
OUTPUT_DIR="${OUTPUT_DIR:-$OUTPUT_ROOT/$RUN_NAME}"

# -----------------------------------------------------------------------------
# Inference settings
# -----------------------------------------------------------------------------
NUM_GPUS="${NUM_GPUS:-8}"
HEIGHT="${HEIGHT:-512}"
WIDTH="${WIDTH:-1024}"
NUM_FRAMES="${NUM_FRAMES:-81}"
FPS="${FPS:-16}"
NUM_INFERENCE_STEPS="${NUM_INFERENCE_STEPS:-50}"
CFG_SCALE="${CFG_SCALE:-5.0}"
SIGMA_SHIFT="${SIGMA_SHIFT:-5.0}"
SEED_BASE="${SEED_BASE:-1}"
LORA_ALPHA="${LORA_ALPHA:-1.0}"
TILE_SIZE="${TILE_SIZE:-30,52}"
TILE_STRIDE="${TILE_STRIDE:-15,26}"
NEGATIVE_PROMPT="${NEGATIVE_PROMPT:-색조가 너무 강함, 과도한 노출, 흐릿한 디테일, 자막, 텍스트, 그림, 정적인 장면, 최저 품질, 저품질, jpeg artifacts, ugly, deformed, disfigured, bad hands, bad face, extra fingers, fused fingers, broken anatomy, cluttered background, many people in background}"

INFER_ENTRYPOINT="${INFER_ENTRYPOINT:-$ROOT/examples/wanvideo/model_training/validate_lora/stereo_batch_infer.py}"

usage() {
  cat <<EOF
Usage:
  $(basename "$0") infer
  $(basename "$0") print-config
  $(basename "$0") print-prompts
  $(basename "$0") print-command
  $(basename "$0") help

Purpose:
  Run Wan2.1 stereo LoRA inference from the trained step checkpoint using
  captions from the local caption dataset and save outputs under infer_output.

Editable knobs (env vars):
  TRAIN_RUN_DIR, CHECKPOINT_STEP, LORA_PATH
  CAPTION_DIR, NUM_EXAMPLES, START_INDEX
  OUTPUT_DIR, NUM_GPUS
  HEIGHT, WIDTH, NUM_FRAMES, FPS
  NUM_INFERENCE_STEPS, CFG_SCALE, SIGMA_SHIFT, SEED_BASE, LORA_ALPHA

Examples:
  $(basename "$0") print-config
  $(basename "$0") print-prompts
  $(basename "$0") infer
  NUM_EXAMPLES=8 $(basename "$0") infer
EOF
}

require_dir() {
  local dir="$1"
  if [[ ! -d "$dir" ]]; then
    echo "[stereo_infer] missing required directory: $dir" >&2
    exit 1
  fi
}

require_file() {
  local path="$1"
  if [[ ! -f "$path" ]]; then
    echo "[stereo_infer] missing required file: $path" >&2
    exit 1
  fi
}

ensure_entrypoint() {
  require_file "$INFER_ENTRYPOINT"
}

ensure_prompt_assets() {
  ensure_entrypoint
  require_dir "$CAPTION_DIR"
  mkdir -p "$OUTPUT_DIR"
}

ensure_infer_assets() {
  ensure_prompt_assets
  require_dir "$TRAIN_RUN_DIR"
  require_file "$LORA_PATH"
  require_dir "$LOCAL_WAN21_MODEL_ROOT"
  require_dir "$TOKENIZER_PATH"
  mkdir -p "$OUTPUT_DIR/logs"
}

print_config() {
  cat <<EOF
[stereo_infer] run_name=$RUN_NAME
[stereo_infer] train_run_dir=$TRAIN_RUN_DIR
[stereo_infer] checkpoint_step=$CHECKPOINT_STEP
[stereo_infer] lora_path=$LORA_PATH
[stereo_infer] model_root=$LOCAL_WAN21_MODEL_ROOT
[stereo_infer] tokenizer_path=$TOKENIZER_PATH
[stereo_infer] caption_dir=$CAPTION_DIR
[stereo_infer] start_index=$START_INDEX
[stereo_infer] num_examples=$NUM_EXAMPLES
[stereo_infer] num_gpus=$NUM_GPUS
[stereo_infer] output_dir=$OUTPUT_DIR
[stereo_infer] input_size=${WIDTH}x${HEIGHT}
[stereo_infer] num_frames=$NUM_FRAMES
[stereo_infer] fps=$FPS
[stereo_infer] num_inference_steps=$NUM_INFERENCE_STEPS
[stereo_infer] cfg_scale=$CFG_SCALE
[stereo_infer] sigma_shift=$SIGMA_SHIFT
[stereo_infer] seed_base=$SEED_BASE
[stereo_infer] lora_alpha=$LORA_ALPHA
[stereo_infer] tile_size=$TILE_SIZE
[stereo_infer] tile_stride=$TILE_STRIDE
EOF
}

build_base_cmd() {
  local -n out_cmd="$1"
  out_cmd=(
    python "$INFER_ENTRYPOINT"
    --caption_dir "$CAPTION_DIR"
    --output_dir "$OUTPUT_DIR"
    --model_root "$LOCAL_WAN21_MODEL_ROOT"
    --tokenizer_path "$TOKENIZER_PATH"
    --lora_path "$LORA_PATH"
    --num_examples "$NUM_EXAMPLES"
    --start_index "$START_INDEX"
    --height "$HEIGHT"
    --width "$WIDTH"
    --num_frames "$NUM_FRAMES"
    --fps "$FPS"
    --num_inference_steps "$NUM_INFERENCE_STEPS"
    --cfg_scale "$CFG_SCALE"
    --sigma_shift "$SIGMA_SHIFT"
    --seed_base "$SEED_BASE"
    --lora_alpha "$LORA_ALPHA"
    --negative_prompt "$NEGATIVE_PROMPT"
    --tile_size "$TILE_SIZE"
    --tile_stride "$TILE_STRIDE"
  )
}

case "$MODE" in
  infer)
    ensure_infer_assets
    print_config
    build_base_cmd BASE_CMD
    for ((gpu=0; gpu<NUM_GPUS; gpu++)); do
      LOG_PATH="$OUTPUT_DIR/logs/gpu${gpu}.log"
      echo "[stereo_infer] launch gpu=$gpu log=$LOG_PATH"
      CUDA_VISIBLE_DEVICES="$gpu" "${BASE_CMD[@]}" --gpu_index "$gpu" --world_size "$NUM_GPUS" >"$LOG_PATH" 2>&1 &
    done
    wait
    echo "[stereo_infer] all workers finished"
    ;;
  print-config)
    print_config
    ;;
  print-prompts)
    ensure_prompt_assets
    build_base_cmd BASE_CMD
    "${BASE_CMD[@]}" --print_selection_only
    ;;
  print-command)
    build_base_cmd BASE_CMD
    for ((gpu=0; gpu<NUM_GPUS; gpu++)); do
      printf 'CUDA_VISIBLE_DEVICES=%q ' "$gpu"
      printf '%q ' "${BASE_CMD[@]}"
      printf '%q ' --gpu_index "$gpu" --world_size "$NUM_GPUS"
      printf '\n'
    done
    ;;
  help|-h|--help)
    usage
    ;;
  *)
    echo "[stereo_infer] unknown mode: $MODE" >&2
    usage >&2
    exit 2
    ;;
esac
