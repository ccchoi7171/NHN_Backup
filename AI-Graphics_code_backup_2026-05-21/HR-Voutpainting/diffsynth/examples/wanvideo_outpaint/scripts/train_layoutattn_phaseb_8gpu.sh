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

RUN_TAG="${RUN_TAG:-phaseb_layoutattn_20260516}"
WANDB_RUN_NAME="${WANDB_RUN_NAME:-hrvo_phaseb_layoutattn_20260516}"
OUTPUT_DIR="${OUTPUT_DIR:-$PROJECT_ROOT/outputs_main/train_wan_outpaint_${RUN_TAG}}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
NUM_PROCESSES="${NUM_PROCESSES:-8}"

mkdir -p "$OUTPUT_DIR"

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
  --max_train_steps 15000 \
  --save_every 500 \
  --validation_every 500 \
  --validation_num_samples 16 \
  --validation_batch_size 2 \
  --use_gradient_checkpointing \
  --enable_layout_attn \
  --enable_wandb \
  --seam_sync_strength 0.5 \
  --wandb_run_name "$WANDB_RUN_NAME"
