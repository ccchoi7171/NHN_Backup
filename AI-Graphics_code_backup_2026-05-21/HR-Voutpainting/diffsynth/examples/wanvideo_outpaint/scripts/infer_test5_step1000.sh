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
OUT_DIR="${OUT_DIR:-$PROJECT_ROOT/infer_output_main/test_step1500_outputs}"

export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false

# -----------------------------------------------------------------------------
# [INFERENCE 공통 설정]
# - 요청된 1000-step checkpoint를 기본값으로 사용한다.
# - infer_output_main/test 안의 *.mp4 와 같은 stem의 *.txt 를 자동 매칭한다.
# - 출력은 infer_output_main/test_step1000_outputs 아래에 저장한다.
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

echo "============================================================"
echo "[infer_test5_step1500] starting batch inference"
echo "  TEST_DIR         : $TEST_DIR"
echo "  OUT_DIR          : $OUT_DIR"
echo "  CHECKPOINT_PATH  : $CHECKPOINT_PATH"
echo "  SAM_CHECKPOINT   : $SAM_CHECKPOINT_PATH"
echo "  NUM_INPUT_VIDEOS : ${#MP4_FILES[@]}"
echo "============================================================"

for MP4 in "${MP4_FILES[@]}"; do
  STEM="$(basename "$MP4" .mp4)"
  TXT="$TEST_DIR/$STEM.txt"
  OUT_MP4="$OUT_DIR/${STEM}_step1500.mp4"
  DEBUG_DIR="$OUT_DIR/${STEM}_debug"

  if [ ! -f "$TXT" ]; then
    echo "[skip] prompt txt missing for stem=$STEM path=$TXT"
    continue
  fi

  PROMPT="$(tr '\n' ' ' < "$TXT" | sed 's/[[:space:]]\+/ /g; s/^ //; s/ $//')"
  if [ -z "$PROMPT" ]; then
    echo "[skip] prompt txt is empty for stem=$STEM path=$TXT"
    continue
  fi

  echo
  echo "------------------------------------------------------------"
  echo "[infer] source_video : $MP4"
  echo "[infer] prompt_txt   : $TXT"
  echo "[infer] output_path  : $OUT_MP4"
  echo "------------------------------------------------------------"

  "$PYTHON_BIN" "$REPO_ROOT/examples/wanvideo_outpaint/inference/infer.py" \
    --source_video "$MP4" \
    --prompt "$PROMPT" \
    --output_path "$OUT_MP4" \
    --debug_dir "$DEBUG_DIR" \
    --checkpoint_path "$CHECKPOINT_PATH" \
    --sam_checkpoint_path "$SAM_CHECKPOINT_PATH" \
    --torch_dtype "$TORCH_DTYPE" \
    --num_frames "$NUM_FRAMES" \
    --seed "$SEED" \
    --final_canvas_size "$FINAL_CANVAS_SIZE" \
    --tile_size "$TILE_H" "$TILE_W" \
    --overlap "$OVERLAP" \
    --tile_batch_size "$TILE_BATCH_SIZE" \
    --num_inference_steps "$NUM_INFERENCE_STEPS" \
    --sigma_shift "$SIGMA_SHIFT" \
    --cfg_scale "$CFG_SCALE" \
    --seam_sync_strength "$SEAM_SYNC_STRENGTH"
done

echo
echo "[infer_test5_step1500] done"
