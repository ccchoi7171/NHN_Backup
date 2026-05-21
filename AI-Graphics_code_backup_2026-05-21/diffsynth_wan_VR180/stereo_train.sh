#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$ROOT/local/vr180/env.sh"
cd "$ROOT"

MODE="${1:-train}"
if [[ $# -gt 0 ]]; then
  shift
fi

# -----------------------------------------------------------------------------
# Experiment identity
# -----------------------------------------------------------------------------
RUN_NAME="${RUN_NAME:-wan21-vr180-stereo-cache161to81-lr5e5-mb12}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$ROOT/models/wan21_vr180_stereo_cache}"
OUTPUT_PATH="${OUTPUT_PATH:-$OUTPUT_ROOT/$RUN_NAME}"

# -----------------------------------------------------------------------------
# Base model / LoRA
# -----------------------------------------------------------------------------
MODEL_ID="${MODEL_ID:-Wan-AI/Wan2.1-T2V-1.3B}"
LOCAL_WAN21_MODEL_ROOT="${LOCAL_WAN21_MODEL_ROOT:-/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/UCPE_VR180/models/Wan-AI/Wan2.1-T2V-1.3B}"
MODEL_PATHS="${MODEL_PATHS:-[\"$LOCAL_WAN21_MODEL_ROOT/diffusion_pytorch_model.safetensors\",\"$LOCAL_WAN21_MODEL_ROOT/models_t5_umt5-xxl-enc-bf16.pth\",\"$LOCAL_WAN21_MODEL_ROOT/Wan2.1_VAE.pth\"]}"
TOKENIZER_PATH="${TOKENIZER_PATH:-$LOCAL_WAN21_MODEL_ROOT/google/umt5-xxl}"
LORA_RANK="${LORA_RANK:-32}"
LORA_TARGET_MODULES="${LORA_TARGET_MODULES:-q,k,v,o,ffn.0,ffn.2}"

# -----------------------------------------------------------------------------
# Cached stereo dataset
#   - train/val cache entries are expected to contain:
#       left_input_latents, right_input_latents, context
#   - on-the-fly concat makes input_latents := cat(left, right, dim=-1)
# -----------------------------------------------------------------------------
TRAIN_CACHE_DIR="${TRAIN_CACHE_DIR:-/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/datasets/cache/cache-Wan2.1-T2V-1.3B-resize512-train}"
VAL_CACHE_DIR="${VAL_CACHE_DIR:-/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/datasets/cache/cache-Wan2.1-T2V-1.3B-resize512-val}"
TRAIN_METADATA_PATH="${TRAIN_METADATA_PATH:-}"
VAL_METADATA_PATH="${VAL_METADATA_PATH:-}"

# -----------------------------------------------------------------------------
# Training geometry / schedule
# -----------------------------------------------------------------------------
HEIGHT="${HEIGHT:-512}"
WIDTH="${WIDTH:-1024}"
NUM_FRAMES="${NUM_FRAMES:-81}"
CACHE_NUM_FRAMES="${CACHE_NUM_FRAMES:-161}"
DATA_SEED="${DATA_SEED:-42}"
LEARNING_RATE="${LEARNING_RATE:-5e-5}"
DATASET_REPEAT="${DATASET_REPEAT:-1}"
VAL_DATASET_REPEAT="${VAL_DATASET_REPEAT:-1}"
NUM_EPOCHS="${NUM_EPOCHS:-5}"
SAVE_STEPS="${SAVE_STEPS:-100}"
VAL_CHECK_STEPS="${VAL_CHECK_STEPS:-1000}"
MAX_VAL_BATCHES="${MAX_VAL_BATCHES:-8}"
DATASET_NUM_WORKERS="${DATASET_NUM_WORKERS:-8}"
VAL_DATASET_NUM_WORKERS="${VAL_DATASET_NUM_WORKERS:-4}"

# -----------------------------------------------------------------------------
# Distributed / effective batch
#   MICRO_BATCH_PER_GPU is now the true DataLoader batch size per GPU.
#   GRADIENT_ACCUMULATION_STEPS is an extra multiplier on top of that.
# -----------------------------------------------------------------------------
NUM_PROCESSES="${NUM_PROCESSES:-8}"
MICRO_BATCH_PER_GPU="${MICRO_BATCH_PER_GPU:-12}"
VAL_MICRO_BATCH_PER_GPU="${VAL_MICRO_BATCH_PER_GPU:-$MICRO_BATCH_PER_GPU}"
TARGET_BATCH_PER_GPU="${TARGET_BATCH_PER_GPU:-$MICRO_BATCH_PER_GPU}"
if (( TARGET_BATCH_PER_GPU % MICRO_BATCH_PER_GPU != 0 )); then
  echo "[stereo_train] TARGET_BATCH_PER_GPU must be divisible by MICRO_BATCH_PER_GPU." >&2
  exit 2
fi
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-$(( TARGET_BATCH_PER_GPU / MICRO_BATCH_PER_GPU ))}"
EFFECTIVE_BATCH_PER_GPU="$(( MICRO_BATCH_PER_GPU * GRADIENT_ACCUMULATION_STEPS ))"
EFFECTIVE_GLOBAL_BATCH="$(( NUM_PROCESSES * EFFECTIVE_BATCH_PER_GPU ))"

# -----------------------------------------------------------------------------
# Validation / resume / logging
# -----------------------------------------------------------------------------
ENABLE_VALIDATION="${ENABLE_VALIDATION:-1}"
AUTO_RESUME="${AUTO_RESUME:-1}"
RESUME_FROM_CHECKPOINT="${RESUME_FROM_CHECKPOINT:-}"
RESUME_STATE_PATH="${RESUME_STATE_PATH:-}"
USE_WANDB="${USE_WANDB:-1}"
WANDB_PROJECT="${WANDB_PROJECT:-wan21-vr180-lora}"
WANDB_RUN_NAME="${WANDB_RUN_NAME:-$RUN_NAME}"
WANDB_ENTITY="${WANDB_ENTITY:-}"
# Existing provided key remains the default; override with env if needed.
WANDB_API_KEY="${WANDB_API_KEY:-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}"

# -----------------------------------------------------------------------------
# Runtime plumbing
# -----------------------------------------------------------------------------
ACCELERATE_CONFIG_RUNTIME="${ACCELERATE_CONFIG_RUNTIME:-$ROOT/data/vr180_stereo_cache/accelerate_8gpu_zero2_runtime.yaml}"
TRAIN_ENTRYPOINT="${TRAIN_ENTRYPOINT:-$ROOT/examples/wanvideo/model_training/train_stereo_cache.py}"

usage() {
  cat <<EOF
Usage:
  $(basename "$0") train [extra training args...]
  $(basename "$0") print-config
  $(basename "$0") print-command
  $(basename "$0") help

This launcher is purpose-built for Wan2.1 T2V stereo LoRA finetuning from
existing cached left/right latent pairs plus cached text context.

Editable knobs (env vars):
  RUN_NAME, OUTPUT_PATH, TRAIN_CACHE_DIR, VAL_CACHE_DIR
  LOCAL_WAN21_MODEL_ROOT, MODEL_PATHS, TOKENIZER_PATH
  HEIGHT, WIDTH, NUM_FRAMES, CACHE_NUM_FRAMES
  LEARNING_RATE, DATASET_REPEAT, NUM_EPOCHS
  SAVE_STEPS, VAL_CHECK_STEPS
  NUM_PROCESSES, MICRO_BATCH_PER_GPU, TARGET_BATCH_PER_GPU, GRADIENT_ACCUMULATION_STEPS
  RESUME_FROM_CHECKPOINT, RESUME_STATE_PATH, AUTO_RESUME

Examples:
  RUN_NAME=myrun $(basename "$0") print-config
  RUN_NAME=myrun $(basename "$0") print-command
  RUN_NAME=myrun USE_WANDB=0 $(basename "$0") train
  RUN_NAME=myrun RESUME_FROM_CHECKPOINT=/path/to/step-1500.safetensors $(basename "$0") train
EOF
}

require_dir() {
  local dir="$1"
  if [[ ! -d "$dir" ]]; then
    echo "[stereo_train] missing required directory: $dir" >&2
    exit 1
  fi
}

require_file() {
  local path="$1"
  if [[ ! -f "$path" ]]; then
    echo "[stereo_train] missing required file: $path" >&2
    exit 1
  fi
}

latest_checkpoint() {
  local output_dir="$1"
  python - "$output_dir" <<'PY'
import glob, os, re, sys
output_dir = sys.argv[1]
pattern = os.path.join(output_dir, "step-*.safetensors")
paths = glob.glob(pattern)
best = None
best_step = -1
for path in paths:
    match = re.search(r"step-(\d+)\.safetensors$", os.path.basename(path))
    if not match:
        continue
    step = int(match.group(1))
    if step > best_step:
        best_step = step
        best = path
print(best or "")
PY
}

resolve_resume_checkpoint() {
  if [[ -n "$RESUME_FROM_CHECKPOINT" ]]; then
    printf '%s\n' "$RESUME_FROM_CHECKPOINT"
    return
  fi
  if [[ "$AUTO_RESUME" == "1" ]]; then
    latest_checkpoint "$OUTPUT_PATH"
    return
  fi
  printf '\n'
}

resolve_resume_state_path() {
  local resume_ckpt="$1"
  if [[ -n "$RESUME_STATE_PATH" ]]; then
    printf '%s\n' "$RESUME_STATE_PATH"
    return
  fi
  if [[ -z "$resume_ckpt" ]]; then
    printf '\n'
    return
  fi
  local candidate="${resume_ckpt%.safetensors}.state"
  if [[ -d "$candidate" ]]; then
    printf '%s\n' "$candidate"
  else
    printf '\n'
  fi
}

write_accelerate_config() {
  mkdir -p "$(dirname "$ACCELERATE_CONFIG_RUNTIME")"
  cat >"$ACCELERATE_CONFIG_RUNTIME" <<EOF
compute_environment: LOCAL_MACHINE
debug: false
deepspeed_config:
  gradient_accumulation_steps: ${GRADIENT_ACCUMULATION_STEPS}
  offload_optimizer_device: cpu
  offload_param_device: cpu
  zero3_init_flag: false
  zero_stage: 2
distributed_type: DEEPSPEED
downcast_bf16: 'no'
enable_cpu_affinity: false
machine_rank: 0
main_training_function: main
mixed_precision: bf16
num_machines: 1
num_processes: ${NUM_PROCESSES}
rdzv_backend: static
same_network: true
tpu_env: []
tpu_use_cluster: false
tpu_use_sudo: false
use_cpu: false
EOF
}

print_config() {
  local resume_ckpt="$1"
  local resume_state_path="$2"
  cat <<EOF
[stereo_train] mode=train
[stereo_train] run_name=$RUN_NAME
[stereo_train] output_path=$OUTPUT_PATH
[stereo_train] model_id=$MODEL_ID
[stereo_train] local_wan21_model_root=$LOCAL_WAN21_MODEL_ROOT
[stereo_train] tokenizer_path=$TOKENIZER_PATH
[stereo_train] train_cache_dir=$TRAIN_CACHE_DIR
[stereo_train] val_cache_dir=$VAL_CACHE_DIR
[stereo_train] train_metadata_path=${TRAIN_METADATA_PATH:-<none>}
[stereo_train] val_metadata_path=${VAL_METADATA_PATH:-<none>}
[stereo_train] input_size=${WIDTH}x${HEIGHT}
[stereo_train] num_frames=$NUM_FRAMES
[stereo_train] cache_num_frames=$CACHE_NUM_FRAMES
[stereo_train] data_seed=$DATA_SEED
[stereo_train] learning_rate=$LEARNING_RATE
[stereo_train] dataset_repeat=$DATASET_REPEAT
[stereo_train] val_dataset_repeat=$VAL_DATASET_REPEAT
[stereo_train] num_epochs=$NUM_EPOCHS
[stereo_train] save_steps=$SAVE_STEPS
[stereo_train] val_check_steps=$VAL_CHECK_STEPS
[stereo_train] max_val_batches=$MAX_VAL_BATCHES
[stereo_train] num_processes=$NUM_PROCESSES
[stereo_train] micro_batch_per_gpu=$MICRO_BATCH_PER_GPU
[stereo_train] val_micro_batch_per_gpu=$VAL_MICRO_BATCH_PER_GPU
[stereo_train] target_batch_per_gpu=$TARGET_BATCH_PER_GPU
[stereo_train] gradient_accumulation_steps=$GRADIENT_ACCUMULATION_STEPS
[stereo_train] effective_batch_per_gpu=$EFFECTIVE_BATCH_PER_GPU
[stereo_train] effective_global_batch=$EFFECTIVE_GLOBAL_BATCH
[stereo_train] enable_validation=$ENABLE_VALIDATION
[stereo_train] resume_checkpoint=${resume_ckpt:-<fresh>}
[stereo_train] resume_state_path=${resume_state_path:-<fresh>}
[stereo_train] wandb_project=$WANDB_PROJECT
[stereo_train] wandb_run_name=$WANDB_RUN_NAME
EOF
}

build_train_command() {
  local resume_ckpt="$1"
  local resume_state_path="$2"
  local -n out_cmd="$3"

  out_cmd=(
    accelerate launch --config_file "$ACCELERATE_CONFIG_RUNTIME" "$TRAIN_ENTRYPOINT"
    --dataset_base_path "$TRAIN_CACHE_DIR"
    --dataset_repeat "$DATASET_REPEAT"
    --batch_size_per_gpu "$MICRO_BATCH_PER_GPU"
    --dataset_num_workers "$DATASET_NUM_WORKERS"
    --gradient_accumulation_steps "$GRADIENT_ACCUMULATION_STEPS"
    --model_paths "$MODEL_PATHS"
    --tokenizer_path "$TOKENIZER_PATH"
    --learning_rate "$LEARNING_RATE"
    --num_epochs "$NUM_EPOCHS"
    --save_steps "$SAVE_STEPS"
    --remove_prefix_in_ckpt "pipe.dit."
    --output_path "$OUTPUT_PATH"
    --lora_base_model "dit"
    --lora_target_modules "$LORA_TARGET_MODULES"
    --lora_rank "$LORA_RANK"
    --task "sft:train"
    --height "$HEIGHT"
    --width "$WIDTH"
    --num_frames "$NUM_FRAMES"
    --cache_num_frames "$CACHE_NUM_FRAMES"
    --data_seed "$DATA_SEED"
    --use_gradient_checkpointing
    --save_training_state
  )

  if [[ -n "$TRAIN_METADATA_PATH" ]]; then
    out_cmd+=(--dataset_metadata_path "$TRAIN_METADATA_PATH")
  fi

  if [[ "$ENABLE_VALIDATION" == "1" ]]; then
    out_cmd+=(
      --val_dataset_base_path "$VAL_CACHE_DIR"
      --val_dataset_repeat "$VAL_DATASET_REPEAT"
      --val_batch_size_per_gpu "$VAL_MICRO_BATCH_PER_GPU"
      --val_dataset_num_workers "$VAL_DATASET_NUM_WORKERS"
      --val_check_steps "$VAL_CHECK_STEPS"
      --max_val_batches "$MAX_VAL_BATCHES"
    )
    if [[ -n "$VAL_METADATA_PATH" ]]; then
      out_cmd+=(--val_dataset_metadata_path "$VAL_METADATA_PATH")
    fi
  fi

  if [[ -n "$resume_ckpt" ]]; then
    out_cmd+=(--lora_checkpoint "$resume_ckpt")
  fi
  if [[ -n "$resume_state_path" ]]; then
    out_cmd+=(--resume_state_path "$resume_state_path")
  fi

  if [[ "$USE_WANDB" == "1" ]]; then
    out_cmd+=(--use_wandb --wandb_project "$WANDB_PROJECT" --wandb_run_name "$WANDB_RUN_NAME")
    if [[ -n "$WANDB_ENTITY" ]]; then
      out_cmd+=(--wandb_entity "$WANDB_ENTITY")
    fi
    if [[ -n "$WANDB_API_KEY" ]]; then
      export WANDB_API_KEY
    fi
  fi
}

require_file "$ROOT/local/vr180/env.sh"
require_file "$TRAIN_ENTRYPOINT"
require_dir "$TRAIN_CACHE_DIR"
require_dir "$LOCAL_WAN21_MODEL_ROOT"
require_file "$LOCAL_WAN21_MODEL_ROOT/diffusion_pytorch_model.safetensors"
require_file "$LOCAL_WAN21_MODEL_ROOT/models_t5_umt5-xxl-enc-bf16.pth"
require_file "$LOCAL_WAN21_MODEL_ROOT/Wan2.1_VAE.pth"
require_dir "$TOKENIZER_PATH"
if [[ "$ENABLE_VALIDATION" == "1" ]]; then
  require_dir "$VAL_CACHE_DIR"
fi

mkdir -p "$OUTPUT_PATH"
write_accelerate_config

case "$MODE" in
  train)
    RESOLVED_RESUME_CHECKPOINT="$(resolve_resume_checkpoint)"
    RESOLVED_RESUME_STATE_PATH="$(resolve_resume_state_path "$RESOLVED_RESUME_CHECKPOINT")"
    if [[ -n "$RESOLVED_RESUME_CHECKPOINT" ]]; then
      require_file "$RESOLVED_RESUME_CHECKPOINT"
    fi
    if [[ -n "$RESOLVED_RESUME_STATE_PATH" ]]; then
      require_dir "$RESOLVED_RESUME_STATE_PATH"
    fi
    print_config "$RESOLVED_RESUME_CHECKPOINT" "$RESOLVED_RESUME_STATE_PATH"
    build_train_command "$RESOLVED_RESUME_CHECKPOINT" "$RESOLVED_RESUME_STATE_PATH" TRAIN_CMD
    echo "[stereo_train] command: ${TRAIN_CMD[*]} $*"
    "${TRAIN_CMD[@]}" "$@"
    ;;
  print-config)
    RESOLVED_RESUME_CHECKPOINT="$(resolve_resume_checkpoint)"
    RESOLVED_RESUME_STATE_PATH="$(resolve_resume_state_path "$RESOLVED_RESUME_CHECKPOINT")"
    if [[ -n "$RESOLVED_RESUME_CHECKPOINT" ]]; then
      require_file "$RESOLVED_RESUME_CHECKPOINT"
    fi
    if [[ -n "$RESOLVED_RESUME_STATE_PATH" ]]; then
      require_dir "$RESOLVED_RESUME_STATE_PATH"
    fi
    print_config "$RESOLVED_RESUME_CHECKPOINT" "$RESOLVED_RESUME_STATE_PATH"
    ;;
  print-command)
    RESOLVED_RESUME_CHECKPOINT="$(resolve_resume_checkpoint)"
    RESOLVED_RESUME_STATE_PATH="$(resolve_resume_state_path "$RESOLVED_RESUME_CHECKPOINT")"
    if [[ -n "$RESOLVED_RESUME_CHECKPOINT" ]]; then
      require_file "$RESOLVED_RESUME_CHECKPOINT"
    fi
    if [[ -n "$RESOLVED_RESUME_STATE_PATH" ]]; then
      require_dir "$RESOLVED_RESUME_STATE_PATH"
    fi
    build_train_command "$RESOLVED_RESUME_CHECKPOINT" "$RESOLVED_RESUME_STATE_PATH" TRAIN_CMD
    printf '%q ' "${TRAIN_CMD[@]}"
    printf '\n'
    ;;
  help|-h|--help)
    usage
    ;;
  *)
    echo "[stereo_train] unknown mode: $MODE" >&2
    usage >&2
    exit 2
    ;;
esac
