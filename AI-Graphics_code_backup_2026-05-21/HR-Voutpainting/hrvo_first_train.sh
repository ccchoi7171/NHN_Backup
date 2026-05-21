#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"

HRVO_PREFIX="${HRVO_PREFIX:-$(conda env list | awk '$1=="HRVO"{print $NF}')}"
if [[ -z "${HRVO_PREFIX}" || ! -x "${HRVO_PREFIX}/bin/accelerate" ]]; then
  echo "ERROR: HRVO conda env를 찾지 못했거나 accelerate가 없습니다." >&2
  echo "       conda env list 에서 HRVO가 보이고, ${HRVO_PREFIX:-<empty>}/bin/accelerate 가 있어야 합니다." >&2
  exit 1
fi

TRAIN_CSV="${TRAIN_CSV:-$REPO_ROOT/dataset/train.csv}"
VAL_CSV="${VAL_CSV:-$REPO_ROOT/dataset/validation.csv}"
VIDEO_ROOT="${VIDEO_ROOT:-$REPO_ROOT}"
OUTPUT_DIR="${OUTPUT_DIR:-$REPO_ROOT/outputs/train_wan_outpaint_first_train}"
MODEL_ROOT="${MODEL_ROOT:-$REPO_ROOT/diffsynth/models/Wan-AI/Wan2.1-T2V-1.3B}"
DIT_MODEL_PATH="${DIT_MODEL_PATH:-$MODEL_ROOT/diffusion_pytorch_model.safetensors}"
TEXT_ENCODER_MODEL_PATH="${TEXT_ENCODER_MODEL_PATH:-$MODEL_ROOT/models_t5_umt5-xxl-enc-bf16.pth}"
VAE_MODEL_PATH="${VAE_MODEL_PATH:-$MODEL_ROOT/Wan2.1_VAE.pth}"
TOKENIZER_PATH="${TOKENIZER_PATH:-$MODEL_ROOT/google/umt5-xxl}"
WANDB_RUN_NAME="${WANDB_RUN_NAME:-wan_outpaint_first_train}"

for required_file in "$TRAIN_CSV" "$VAL_CSV" "$DIT_MODEL_PATH" "$TEXT_ENCODER_MODEL_PATH" "$VAE_MODEL_PATH"; do
  if [[ ! -f "$required_file" ]]; then
    echo "ERROR: required file not found: $required_file" >&2
    exit 1
  fi
done

if [[ ! -d "$TOKENIZER_PATH" ]]; then
  echo "ERROR: tokenizer dir not found: $TOKENIZER_PATH" >&2
  exit 1
fi

mkdir -p "$OUTPUT_DIR"

echo "[run_train_wan_outpaint_8gpu]"
echo "REPO_ROOT=$REPO_ROOT"
echo "HRVO_PREFIX=$HRVO_PREFIX"
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
echo "TRAIN_CSV=$TRAIN_CSV"
echo "VAL_CSV=$VAL_CSV"
echo "VIDEO_ROOT=$VIDEO_ROOT"
echo "OUTPUT_DIR=$OUTPUT_DIR"
echo "MODEL_ROOT=$MODEL_ROOT"
echo "DIT_MODEL_PATH=$DIT_MODEL_PATH"
echo "TEXT_ENCODER_MODEL_PATH=$TEXT_ENCODER_MODEL_PATH"
echo "VAE_MODEL_PATH=$VAE_MODEL_PATH"
echo "TOKENIZER_PATH=$TOKENIZER_PATH"
echo "WANDB_RUN_NAME=$WANDB_RUN_NAME"

exec "$HRVO_PREFIX/bin/accelerate" launch \
  --num_processes 8 \
  --mixed_precision bf16 \
  diffsynth/examples/wanvideo_outpaint/model_training/train.py \
  --dataset_metadata_path "$TRAIN_CSV" \
  --dataset_base_path "$VIDEO_ROOT" \
  --validation_metadata_path "$VAL_CSV" \
  --validation_base_path "$VIDEO_ROOT" \
  --output_dir "$OUTPUT_DIR" \
  --model_path "$DIT_MODEL_PATH" \
  --model_path "$TEXT_ENCODER_MODEL_PATH" \
  --model_path "$VAE_MODEL_PATH" \
  --tokenizer_path "$TOKENIZER_PATH" \
  --torch_dtype bf16 \
  --num_frames 81 \
  --batch_size 6 \
  --gradient_accumulation_steps 1 \
  --learning_rate 5e-5 \
  --weight_decay 0.0 \
  --max_grad_norm 1.0 \
  --max_train_steps 20000 \
  --log_every 1 \
  --save_every 500 \
  --validation_every 500 \
  --validation_num_samples 16 \
  --validation_batch_size 1 \
  --use_gradient_checkpointing \
  --enable_layout_attn \
  --enable_wandb \
  --wandb_run_name "$WANDB_RUN_NAME"
