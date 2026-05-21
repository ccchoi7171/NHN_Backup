#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
PROJECT_ROOT="/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting"
HRVO_ENV_ROOT="/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/miniforge3/envs/HRVO"
PYTHON_BIN="$HRVO_ENV_ROOT/bin/python"
ACCELERATE_BIN="$HRVO_ENV_ROOT/bin/accelerate"
TORCHRUN_BIN="$HRVO_ENV_ROOT/bin/torchrun"
SAM_CHECKPOINT_PATH="${SAM_CHECKPOINT_PATH:-/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/HRVO/models/sam/sam_vit_b_01ec64.pth}"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false

# -----------------------------------------------------------------------------
# 기준 실험 이름 / 출력 경로
# - train_layoutattn_phaseb_8gpu.sh 와 동일한 기본값을 유지한다.
# - 같은 실험을 "이어서" 돌릴 때는 기본적으로 같은 RUN_TAG / WANDB_RUN_NAME / OUTPUT_DIR를 유지하는 것이 가장 안전하다.
# -----------------------------------------------------------------------------
RUN_TAG="${RUN_TAG:-phaseb_layoutattn_20260516}"
WANDB_RUN_NAME="${WANDB_RUN_NAME:-hrvo_phaseb_layoutattn_20260516}"
OUTPUT_DIR="${OUTPUT_DIR:-$PROJECT_ROOT/outputs_main/train_wan_outpaint_${RUN_TAG}}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
NUM_PROCESSES="${NUM_PROCESSES:-8}"
MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-15000}"

# -----------------------------------------------------------------------------
# [RESUME CHECKPOINT 설정]
# - 1000-step checkpoint부터 이어서 학습하도록 기본값을 잡는다.
# - 필요하면 RESUME_STEP 또는 RESUME_CHECKPOINT를 환경변수로 override 가능하다.
# - 코드상 --max_train_steps 는 "추가로 몇 step"이 아니라 "최종 global_step 목표"이므로
#   1000-step에서 이어도 기본 MAX_TRAIN_STEPS=15000 이면 15000까지 이어서 학습한다.
# -----------------------------------------------------------------------------
RESUME_STEP="${RESUME_STEP:-1500}"
RESUME_CHECKPOINT="${RESUME_CHECKPOINT:-$OUTPUT_DIR/checkpoint-global-step-${RESUME_STEP}.pt}"

# -----------------------------------------------------------------------------
# [W&B RESUME 관련 주석]
# - 이 training code는 --resume_checkpoint 내부에 저장된 wandb run_id를 읽어서 resume한다.
# - 또한 OUTPUT_DIR 안의 wandb_run.json 도 함께 참고한다.
# - 따라서 같은 run으로 자연스럽게 이어가려면:
#   1) 같은 OUTPUT_DIR 유지
#   2) 같은 WANDB_RUN_NAME 유지
#   3) 반드시 --resume_checkpoint 전달
# 를 권장한다.
# -----------------------------------------------------------------------------

mkdir -p "$OUTPUT_DIR"

if [ ! -f "$RESUME_CHECKPOINT" ]; then
  echo "[resume-error] checkpoint not found: $RESUME_CHECKPOINT" >&2
  echo "[resume-error] Set RESUME_CHECKPOINT=/path/to/checkpoint-global-step-1500.pt or adjust RESUME_STEP." >&2
  exit 1
fi

echo "============================================================"
echo "[train_sequential_8gpu] starting resume training"
echo "  RUN_TAG         : $RUN_TAG"
echo "  WANDB_RUN_NAME  : $WANDB_RUN_NAME"
echo "  OUTPUT_DIR      : $OUTPUT_DIR"
echo "  RESUME_STEP     : $RESUME_STEP"
echo "  RESUME_CHECKPOINT: $RESUME_CHECKPOINT"
echo "  MAX_TRAIN_STEPS : $MAX_TRAIN_STEPS"
echo "  CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"
echo "  NUM_PROCESSES   : $NUM_PROCESSES"
echo "============================================================"

CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" \
"$ACCELERATE_BIN" launch \
  --num_processes "$NUM_PROCESSES" \
  --mixed_precision bf16 \
  "$REPO_ROOT/examples/wanvideo_outpaint/model_training/train.py" \
  --dataset_metadata_path "$PROJECT_ROOT/dataset/train.csv" \
  --dataset_base_path "$PROJECT_ROOT" \
  --validation_metadata_path "$PROJECT_ROOT/dataset/validation.csv" \
  --validation_base_path "$PROJECT_ROOT" \
  --output_dir "$OUTPUT_DIR" \
  --sam_checkpoint_path "$SAM_CHECKPOINT_PATH" \
  --torch_dtype bf16 \
  --num_frames 81 \
  --target_fps 16 \
  --batch_size 12 \
  --gradient_accumulation_steps 1 \
  --learning_rate 5e-5 \
  --max_train_steps "$MAX_TRAIN_STEPS" \
  --save_every 500 \
  --validation_every 500 \
  --validation_num_samples 16 \
  --validation_batch_size 2 \
  --use_gradient_checkpointing \
  --enable_layout_attn \
  --enable_wandb \
  --seam_sync_strength 0.5 \
  --wandb_run_name "$WANDB_RUN_NAME" \
  --resume_checkpoint "$RESUME_CHECKPOINT"
