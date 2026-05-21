#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
PROJECT_ROOT="/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting"
HRVO_ENV_ROOT="/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/miniforge3/envs/HRVO"

PYTHON_BIN="$HRVO_ENV_ROOT/bin/python"
SAM_CHECKPOINT_PATH="${SAM_CHECKPOINT_PATH:-$PROJECT_ROOT/HRVO/models/sam/sam_vit_b_01ec64.pth}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-$PROJECT_ROOT/outputs_main/train_wan_outpaint_phaseb_layoutattn_20260516/checkpoint-global-step-1500.pt}"
TEST_DIR="${TEST_DIR:-$PROJECT_ROOT/infer_output_main/test}"
OUT_DIR="${OUT_DIR:-$PROJECT_ROOT/infer_output_main/test_step1500_parallel_5gpu_outputs}"

export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false

# -----------------------------------------------------------------------------
# [GPU 병렬 실행 설정]
# - 기본값은 GPU 0,1,2,3,4를 사용한다.
# - 각 mp4 1개를 GPU 1개에 배정해서 동시에 5개 inference를 돌린다.
# - 다른 GPU 조합을 쓰고 싶으면 GPU_IDS_CSV=0,2,4,6,7 형태로 override 가능하다.
# -----------------------------------------------------------------------------
GPU_IDS_CSV="${GPU_IDS_CSV:-0,1,2,3,4}"
IFS=',' read -r -a GPU_IDS <<< "$GPU_IDS_CSV"

# -----------------------------------------------------------------------------
# [INFERENCE 공통 설정]
# - 요청된 1500-step checkpoint를 기본값으로 사용한다.
# - infer_output_main/test 안의 *.mp4 와 같은 stem의 *.txt 를 자동 매칭한다.
# - txt가 없거나 비어 있어도 skip하지 않고 빈 prompt("")로 inference를 진행한다.
# -----------------------------------------------------------------------------
TORCH_DTYPE="${TORCH_DTYPE:-bf16}"
NUM_FRAMES="${NUM_FRAMES:-81}"
SEED="${SEED:-0}"
FINAL_CANVAS_SIZE="${FINAL_CANVAS_SIZE:-1080x1920}"
TILE_H="${TILE_H:-512}"
TILE_W="${TILE_W:-512}"
OVERLAP="${OVERLAP:-128}"
TILE_BATCH_SIZE="${TILE_BATCH_SIZE:-1}"
NUM_INFERENCE_STEPS="${NUM_INFERENCE_STEPS:-30}"
SIGMA_SHIFT="${SIGMA_SHIFT:-5.0}"
CFG_SCALE="${CFG_SCALE:-1.0}"
SEAM_SYNC_STRENGTH="${SEAM_SYNC_STRENGTH:-0.5}"

mkdir -p "$OUT_DIR"

if [ ! -f "$CHECKPOINT_PATH" ]; then
  echo "[infer-error] checkpoint not found: $CHECKPOINT_PATH" >&2
  exit 1
fi

if [ ! -f "$SAM_CHECKPOINT_PATH" ]; then
  echo "[infer-error] SAM checkpoint not found: $SAM_CHECKPOINT_PATH" >&2
  exit 1
fi

if [ ! -d "$TEST_DIR" ]; then
  echo "[infer-error] test directory not found: $TEST_DIR" >&2
  exit 1
fi

shopt -s nullglob
MP4_FILES=("$TEST_DIR"/*.mp4)
shopt -u nullglob

if [ "${#MP4_FILES[@]}" -eq 0 ]; then
  echo "[infer-error] no mp4 files found under: $TEST_DIR" >&2
  exit 1
fi

if [ "${#MP4_FILES[@]}" -gt "${#GPU_IDS[@]}" ]; then
  echo "[infer-error] not enough GPUs for one-job-per-GPU parallel run." >&2
  echo "[infer-error] mp4_count=${#MP4_FILES[@]} gpu_count=${#GPU_IDS[@]} GPU_IDS_CSV=$GPU_IDS_CSV" >&2
  exit 1
fi

echo "============================================================"
echo "[infer_test5_step1500_parallel_5gpu] starting parallel batch inference"
echo "  TEST_DIR         : $TEST_DIR"
echo "  OUT_DIR          : $OUT_DIR"
echo "  CHECKPOINT_PATH  : $CHECKPOINT_PATH"
echo "  SAM_CHECKPOINT   : $SAM_CHECKPOINT_PATH"
echo "  GPU_IDS_CSV      : $GPU_IDS_CSV"
echo "  NUM_INPUT_VIDEOS : ${#MP4_FILES[@]}"
echo "============================================================"

declare -a PIDS=()
declare -a JOB_NAMES=()
declare -a JOB_GPUS=()

for INDEX in "${!MP4_FILES[@]}"; do
  MP4="${MP4_FILES[$INDEX]}"
  GPU_ID="${GPU_IDS[$INDEX]}"
  STEM="$(basename "$MP4" .mp4)"
  TXT="$TEST_DIR/$STEM.txt"
  OUT_MP4="$OUT_DIR/${STEM}_step1500.mp4"
  DEBUG_DIR="$OUT_DIR/${STEM}_debug"
  LOG_PATH="$OUT_DIR/${STEM}_gpu${GPU_ID}.log"

  # ---------------------------------------------------------------------------
  # [EMPTY / MISSING TXT 허용]
  # - txt가 없으면 빈 prompt("") 로 진행한다.
  # - txt가 비어 있어도 그대로 빈 prompt("") 로 진행한다.
  # ---------------------------------------------------------------------------
  PROMPT=""
  if [ -f "$TXT" ]; then
    PROMPT="$(tr '\n' ' ' < "$TXT" | sed 's/[[:space:]]\+/ /g; s/^ //; s/ $//')"
  fi

  echo
  echo "------------------------------------------------------------"
  echo "[launch] stem         : $STEM"
  echo "[launch] gpu          : $GPU_ID"
  echo "[launch] source_video : $MP4"
  echo "[launch] prompt_txt   : $TXT"
  echo "[launch] output_path  : $OUT_MP4"
  echo "[launch] log_path     : $LOG_PATH"
  if [ -z "$PROMPT" ]; then
    echo "[launch] prompt_mode  : EMPTY_PROMPT"
  else
    echo "[launch] prompt_mode  : TXT_PROMPT"
  fi
  echo "------------------------------------------------------------"

  (
    set -euo pipefail
    CUDA_VISIBLE_DEVICES="$GPU_ID" \
    "$PYTHON_BIN" "$REPO_ROOT/examples/wanvideo_outpaint/inference/infer.py" \
      --source_video "$MP4" \
      --prompt "$PROMPT" \
      --output_path "$OUT_MP4" \
      --debug_dir "$DEBUG_DIR" \
      --checkpoint_path "$CHECKPOINT_PATH" \
      --sam_checkpoint_path "$SAM_CHECKPOINT_PATH" \
      --device cuda \
      --torch_dtype "$TORCH_DTYPE" \
      --num_frames "$NUM_FRAMES" \
      --seed "$((SEED + INDEX))" \
      --final_canvas_size "$FINAL_CANVAS_SIZE" \
      --tile_size "$TILE_H" "$TILE_W" \
      --overlap "$OVERLAP" \
      --tile_batch_size "$TILE_BATCH_SIZE" \
      --num_inference_steps "$NUM_INFERENCE_STEPS" \
      --sigma_shift "$SIGMA_SHIFT" \
      --cfg_scale "$CFG_SCALE" \
      --seam_sync_strength "$SEAM_SYNC_STRENGTH"
  ) >"$LOG_PATH" 2>&1 &

  PIDS+=("$!")
  JOB_NAMES+=("$STEM")
  JOB_GPUS+=("$GPU_ID")
done

FAIL_COUNT=0
for INDEX in "${!PIDS[@]}"; do
  PID="${PIDS[$INDEX]}"
  STEM="${JOB_NAMES[$INDEX]}"
  GPU_ID="${JOB_GPUS[$INDEX]}"
  if wait "$PID"; then
    echo "[done] stem=$STEM gpu=$GPU_ID pid=$PID"
  else
    echo "[fail] stem=$STEM gpu=$GPU_ID pid=$PID log=$OUT_DIR/${STEM}_gpu${GPU_ID}.log" >&2
    FAIL_COUNT=$((FAIL_COUNT + 1))
  fi
done

if [ "$FAIL_COUNT" -ne 0 ]; then
  echo "[infer_test5_step1500_parallel_5gpu] completed with failures: $FAIL_COUNT" >&2
  exit 1
fi

echo
echo "[infer_test5_step1500_parallel_5gpu] all jobs finished successfully"
