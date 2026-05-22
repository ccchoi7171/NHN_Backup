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
RUN_NAME="${RUN_NAME:-wan21-vr180-stereo-cache-all-abal-lr5e5-mb12-step1500}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$ROOT/models/wan21_vr180_stereo_cache_all_abal}"
OUTPUT_PATH="${OUTPUT_PATH:-$OUTPUT_ROOT/$RUN_NAME}"

# -----------------------------------------------------------------------------
# Base model / LoRA
# -----------------------------------------------------------------------------
MODEL_ID="${MODEL_ID:-Wan-AI/Wan2.1-T2V-1.3B}"
LOCAL_WAN21_MODEL_ROOT="${LOCAL_WAN21_MODEL_ROOT:-/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/diffsynth/models/Wan-AI/Wan2.1-T2V-1.3B}"
MODEL_PATHS="${MODEL_PATHS:-[\"$LOCAL_WAN21_MODEL_ROOT/diffusion_pytorch_model.safetensors\",\"$LOCAL_WAN21_MODEL_ROOT/models_t5_umt5-xxl-enc-bf16.pth\",\"$LOCAL_WAN21_MODEL_ROOT/Wan2.1_VAE.pth\"]}"
TOKENIZER_PATH="${TOKENIZER_PATH:-$LOCAL_WAN21_MODEL_ROOT/google/umt5-xxl}"
LORA_RANK="${LORA_RANK:-32}"
LORA_TARGET_MODULES="${LORA_TARGET_MODULES:-q,k,v,o,ffn.0,ffn.2}"

# -----------------------------------------------------------------------------
# Cached stereo dataset
#   - train cache entries may contain either:
#       input_latents, context
#     or:
#       left_input_latents, right_input_latents, context
#   - train_abal.csv with absolute cache_path entries is the preferred train input.
#   - validation can still reuse the existing left/right cache.
# -----------------------------------------------------------------------------
TRAIN_CACHE_DIR="${TRAIN_CACHE_DIR:-/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/KCGS/dataset}"
VAL_CACHE_DIR="${VAL_CACHE_DIR:-/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/datasets/cache/cache-Wan2.1-T2V-1.3B-resize512-val}"
DEFAULT_TRAIN_METADATA_PATH="${DEFAULT_TRAIN_METADATA_PATH:-$ROOT/train_abal.csv}"
TRAIN_METADATA_PATH="${TRAIN_METADATA_PATH:-$ROOT/train_abal.csv}"
VAL_METADATA_PATH="${VAL_METADATA_PATH:-}"
TRAIN_CLIP_CSV_PATH="${TRAIN_CLIP_CSV_PATH:-/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/KCGS/random_sampling_ver2.csv}"
TRAIN_CLIP_CSV_KEY="${TRAIN_CLIP_CSV_KEY:-clip_name}"
TRAIN_CACHE_LOOKUP_DIRS="${TRAIN_CACHE_LOOKUP_DIRS:-/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/KCGS/dataset/cache:/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/KCGS/dataset/cache2:/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/KCGS/dataset/outlier_cache:/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/KCGS/dataset/outlier_cache2}"
AUTO_BUILD_TRAIN_METADATA_FROM_CLIP_CSV="${AUTO_BUILD_TRAIN_METADATA_FROM_CLIP_CSV:-1}"
STRICT_TRAIN_CLIP_RESOLUTION="${STRICT_TRAIN_CLIP_RESOLUTION:-1}"
TRAIN_METADATA_OUTPUT_PATH="${TRAIN_METADATA_OUTPUT_PATH:-$OUTPUT_PATH/train_metadata.resolved_from_clip_csv.csv}"

# -----------------------------------------------------------------------------
# Training geometry / schedule
#   - NUM_FRAMES is the max train length.
#   - cache shorter than NUM_FRAMES is allowed.
#   - cache longer than NUM_FRAMES is cropped to NUM_FRAMES.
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
MAX_STEPS="${MAX_STEPS:-1500}"
SAVE_STEPS="${SAVE_STEPS:-100}"
VAL_CHECK_STEPS="${VAL_CHECK_STEPS:-1500}"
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
  echo "[stereo_train_abal] TARGET_BATCH_PER_GPU must be divisible by MICRO_BATCH_PER_GPU." >&2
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

This launcher is purpose-built for the Wan2.1 T2V stereo LoRA ablation run from
train_abal.csv, using the same cached fused stereo latent / left-right cache
training path as stereo_train_all.sh.

Editable knobs (env vars):
  RUN_NAME, OUTPUT_PATH, TRAIN_CACHE_DIR, VAL_CACHE_DIR
  TRAIN_CLIP_CSV_PATH, TRAIN_CLIP_CSV_KEY, TRAIN_CACHE_LOOKUP_DIRS
  AUTO_BUILD_TRAIN_METADATA_FROM_CLIP_CSV, STRICT_TRAIN_CLIP_RESOLUTION
  TRAIN_METADATA_OUTPUT_PATH, TRAIN_METADATA_PATH, VAL_METADATA_PATH
  LOCAL_WAN21_MODEL_ROOT, MODEL_PATHS, TOKENIZER_PATH
  HEIGHT, WIDTH, NUM_FRAMES, CACHE_NUM_FRAMES
  LEARNING_RATE, DATASET_REPEAT, NUM_EPOCHS, MAX_STEPS
  SAVE_STEPS, VAL_CHECK_STEPS
  NUM_PROCESSES, MICRO_BATCH_PER_GPU, TARGET_BATCH_PER_GPU, GRADIENT_ACCUMULATION_STEPS
  RESUME_FROM_CHECKPOINT, RESUME_STATE_PATH, AUTO_RESUME

Examples:
  RUN_NAME=myrun $(basename "$0") print-config
  RUN_NAME=myrun $(basename "$0") print-command
  TRAIN_METADATA_PATH=$ROOT/train_abal.csv RUN_NAME=myrun $(basename "$0") train
  RUN_NAME=myrun USE_WANDB=0 $(basename "$0") train
EOF
}

require_dir() {
  local dir="$1"
  if [[ ! -d "$dir" ]]; then
    echo "[stereo_train_abal] missing required directory: $dir" >&2
    exit 1
  fi
}

require_file() {
  local path="$1"
  if [[ ! -f "$path" ]]; then
    echo "[stereo_train_abal] missing required file: $path" >&2
    exit 1
  fi
}

metadata_has_cache_paths() {
  local metadata_path="$1"
  python - "$metadata_path" <<'PY'
import csv
import json
import sys

metadata_path = sys.argv[1]
cache_keys = {"cache_path", "cache_file", "pth_path", "file_path", "path"}

if metadata_path.endswith(".json"):
    with open(metadata_path, "r", encoding="utf-8") as f:
        rows = json.load(f)
    keys = set(rows[0].keys()) if rows else set()
elif metadata_path.endswith(".jsonl"):
    keys = set()
    with open(metadata_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            keys = set(json.loads(line).keys())
            break
else:
    with open(metadata_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        keys = set(reader.fieldnames or [])

sys.exit(0 if keys & cache_keys else 1)
PY
}

validate_train_metadata() {
  local metadata_path="$1"
  local base_path="$2"
  python - "$metadata_path" "$base_path" <<'PY'
import csv
import json
import os
import sys
from collections import Counter

metadata_path, base_path = sys.argv[1:3]
cache_keys = ("cache_path", "cache_file", "pth_path", "file_path", "path")

def load_rows(path):
    if path.endswith(".json"):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    if path.endswith(".jsonl"):
        rows = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))

rows = load_rows(metadata_path)
if not rows:
    raise SystemExit(f"[stereo_train_abal] metadata has no rows: {metadata_path}")

first_keys = set(rows[0].keys())
cache_key = next((key for key in cache_keys if key in first_keys), None)
if cache_key is None:
    raise SystemExit(
        f"[stereo_train_abal] metadata must contain one of {cache_keys} for cache-based training: {metadata_path}"
    )

source_counts = Counter()
missing = []
relative = 0

for idx, row in enumerate(rows, start=2):
    raw_path = row.get(cache_key)
    if not isinstance(raw_path, str) or not raw_path.strip():
        missing.append((idx, "<empty cache_path>"))
        continue
    resolved_path = raw_path if os.path.isabs(raw_path) else os.path.join(base_path, raw_path)
    if not os.path.isabs(raw_path):
        relative += 1
    if not os.path.isfile(resolved_path):
        missing.append((idx, resolved_path))
        continue
    source_counts[os.path.dirname(resolved_path)] += 1

if missing:
    preview = ", ".join(f"{path}@line{line}" for line, path in missing[:20])
    more = "" if len(missing) <= 20 else f" ... (+{len(missing) - 20} more)"
    raise SystemExit(
        "[stereo_train_abal] metadata references missing cache files. "
        f"missing={len(missing)} preview=[{preview}]{more}"
    )

ordered_sources = ", ".join(
    f"{source_dir}:{count}" for source_dir, count in sorted(source_counts.items(), key=lambda item: item[0])
)
print(
    "[stereo_train_abal] validated train metadata: "
    f"path={metadata_path} rows={len(rows)} relative_paths={relative} "
    f"sources=[{ordered_sources}]",
    file=sys.stderr,
)
PY
}

generate_train_metadata_from_clip_csv() {
  local clip_csv_path="$1"
  local output_csv_path="$2"
  local clip_key="$3"
  local lookup_dirs="$4"
  local strict_resolution="$5"
  mkdir -p "$(dirname "$output_csv_path")"
  python - "$clip_csv_path" "$output_csv_path" "$clip_key" "$lookup_dirs" "$strict_resolution" <<'PY'
import csv
import os
import sys
from pathlib import Path

clip_csv_path, output_csv_path, clip_key, lookup_dirs_arg, strict_resolution = sys.argv[1:6]
lookup_dirs = []
seen_dirs = set()
for raw_dir in lookup_dirs_arg.split(os.pathsep):
    raw_dir = raw_dir.strip()
    if not raw_dir:
        continue
    abs_dir = os.path.abspath(raw_dir)
    if abs_dir in seen_dirs:
        continue
    seen_dirs.add(abs_dir)
    lookup_dirs.append(abs_dir)

if not lookup_dirs:
    raise SystemExit("[stereo_train_abal] TRAIN_CACHE_LOOKUP_DIRS is empty.")

existing_dirs = [path for path in lookup_dirs if os.path.isdir(path)]
missing_dirs = [path for path in lookup_dirs if not os.path.isdir(path)]
if not existing_dirs:
    raise SystemExit(
        "[stereo_train_abal] None of TRAIN_CACHE_LOOKUP_DIRS exist: "
        + ", ".join(lookup_dirs)
    )

for missing_dir in missing_dirs:
    print(f"[stereo_train_abal] warning: lookup directory does not exist yet: {missing_dir}", file=sys.stderr)

with open(clip_csv_path, "r", encoding="utf-8", newline="") as f:
    reader = csv.DictReader(f)
    fieldnames = list(reader.fieldnames or [])
    if clip_key not in fieldnames:
        raise SystemExit(
            f"[stereo_train_abal] CSV {clip_csv_path} is missing required column: {clip_key}. "
            f"Available columns: {fieldnames}"
        )

    output_fieldnames = fieldnames[:]
    for extra_key in ("cache_path", "cache_source_dir"):
        if extra_key not in output_fieldnames:
            output_fieldnames.append(extra_key)

    resolved_rows = []
    missing_clips = []
    resolved_count = 0
    source_counts = {}
    recursive_hits = 0

    for row_number, row in enumerate(reader, start=2):
        clip_name = (row.get(clip_key) or "").strip()
        if not clip_name:
            missing_clips.append((row_number, "<empty clip_name>"))
            continue

        resolved_path = None
        for lookup_dir in existing_dirs:
            candidate = os.path.join(lookup_dir, f"{clip_name}.pth")
            if os.path.isfile(candidate):
                resolved_path = os.path.abspath(candidate)
                break

        if resolved_path is None:
            for lookup_dir in existing_dirs:
                matches = sorted(Path(lookup_dir).rglob(f"{clip_name}.pth"))
                if matches:
                    resolved_path = str(matches[0].resolve())
                    recursive_hits += 1
                    break

        if resolved_path is None:
            missing_clips.append((row_number, clip_name))
            continue

        row["cache_path"] = resolved_path
        row["cache_source_dir"] = os.path.dirname(resolved_path)
        resolved_rows.append(row)
        resolved_count += 1
        source_counts[row["cache_source_dir"]] = source_counts.get(row["cache_source_dir"], 0) + 1

if missing_clips and strict_resolution == "1":
    preview = ", ".join(f"{clip}@line{line}" for line, clip in missing_clips[:20])
    more = "" if len(missing_clips) <= 20 else f" ... (+{len(missing_clips) - 20} more)"
    raise SystemExit(
        "[stereo_train_abal] Failed to resolve all clip_name values to .pth files. "
        f"missing={len(missing_clips)} preview=[{preview}]{more}"
    )

with open(output_csv_path, "w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=output_fieldnames)
    writer.writeheader()
    writer.writerows(resolved_rows)

ordered_sources = ", ".join(
    f"{source_dir}:{count}" for source_dir, count in sorted(source_counts.items(), key=lambda item: item[0])
)
print(
    "[stereo_train_abal] generated train metadata from clip CSV: "
    f"input={clip_csv_path} output={output_csv_path} "
    f"resolved={resolved_count} missing={len(missing_clips)} "
    f"recursive_hits={recursive_hits} sources=[{ordered_sources}]",
    file=sys.stderr,
)
PY
}

resolve_train_metadata_path() {
  if [[ -n "$TRAIN_METADATA_PATH" ]]; then
    require_file "$TRAIN_METADATA_PATH"
    if metadata_has_cache_paths "$TRAIN_METADATA_PATH"; then
      validate_train_metadata "$TRAIN_METADATA_PATH" "$TRAIN_CACHE_DIR"
      printf '%s\n' "$TRAIN_METADATA_PATH"
      return
    fi
    generate_train_metadata_from_clip_csv \
      "$TRAIN_METADATA_PATH" \
      "$TRAIN_METADATA_OUTPUT_PATH" \
      "$TRAIN_CLIP_CSV_KEY" \
      "$TRAIN_CACHE_LOOKUP_DIRS" \
      "$STRICT_TRAIN_CLIP_RESOLUTION"
    validate_train_metadata "$TRAIN_METADATA_OUTPUT_PATH" "$TRAIN_CACHE_DIR"
    printf '%s\n' "$TRAIN_METADATA_OUTPUT_PATH"
    return
  fi
  if [[ -f "$DEFAULT_TRAIN_METADATA_PATH" ]]; then
    validate_train_metadata "$DEFAULT_TRAIN_METADATA_PATH" "$TRAIN_CACHE_DIR"
    printf '%s\n' "$DEFAULT_TRAIN_METADATA_PATH"
    return
  fi
  if [[ "$AUTO_BUILD_TRAIN_METADATA_FROM_CLIP_CSV" != "1" ]]; then
    printf '\n'
    return
  fi
  require_file "$TRAIN_CLIP_CSV_PATH"
  generate_train_metadata_from_clip_csv \
    "$TRAIN_CLIP_CSV_PATH" \
    "$TRAIN_METADATA_OUTPUT_PATH" \
    "$TRAIN_CLIP_CSV_KEY" \
    "$TRAIN_CACHE_LOOKUP_DIRS" \
    "$STRICT_TRAIN_CLIP_RESOLUTION"
  validate_train_metadata "$TRAIN_METADATA_OUTPUT_PATH" "$TRAIN_CACHE_DIR"
  printf '%s\n' "$TRAIN_METADATA_OUTPUT_PATH"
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
[stereo_train_abal] mode=train
[stereo_train_abal] run_name=$RUN_NAME
[stereo_train_abal] output_path=$OUTPUT_PATH
[stereo_train_abal] model_id=$MODEL_ID
[stereo_train_abal] local_wan21_model_root=$LOCAL_WAN21_MODEL_ROOT
[stereo_train_abal] tokenizer_path=$TOKENIZER_PATH
[stereo_train_abal] train_cache_dir=$TRAIN_CACHE_DIR
[stereo_train_abal] val_cache_dir=$VAL_CACHE_DIR
[stereo_train_abal] default_train_metadata_path=$DEFAULT_TRAIN_METADATA_PATH
[stereo_train_abal] train_clip_csv_path=$TRAIN_CLIP_CSV_PATH
[stereo_train_abal] train_clip_csv_key=$TRAIN_CLIP_CSV_KEY
[stereo_train_abal] train_cache_lookup_dirs=$TRAIN_CACHE_LOOKUP_DIRS
[stereo_train_abal] auto_build_train_metadata_from_clip_csv=$AUTO_BUILD_TRAIN_METADATA_FROM_CLIP_CSV
[stereo_train_abal] strict_train_clip_resolution=$STRICT_TRAIN_CLIP_RESOLUTION
[stereo_train_abal] train_metadata_output_path=$TRAIN_METADATA_OUTPUT_PATH
[stereo_train_abal] train_metadata_path=${TRAIN_METADATA_PATH:-<none>}
[stereo_train_abal] val_metadata_path=${VAL_METADATA_PATH:-<none>}
[stereo_train_abal] input_size=${WIDTH}x${HEIGHT}
[stereo_train_abal] num_frames=$NUM_FRAMES
[stereo_train_abal] cache_num_frames=$CACHE_NUM_FRAMES
[stereo_train_abal] data_seed=$DATA_SEED
[stereo_train_abal] learning_rate=$LEARNING_RATE
[stereo_train_abal] dataset_repeat=$DATASET_REPEAT
[stereo_train_abal] val_dataset_repeat=$VAL_DATASET_REPEAT
[stereo_train_abal] num_epochs=$NUM_EPOCHS
[stereo_train_abal] max_steps=$MAX_STEPS
[stereo_train_abal] save_steps=$SAVE_STEPS
[stereo_train_abal] val_check_steps=$VAL_CHECK_STEPS
[stereo_train_abal] max_val_batches=$MAX_VAL_BATCHES
[stereo_train_abal] num_processes=$NUM_PROCESSES
[stereo_train_abal] micro_batch_per_gpu=$MICRO_BATCH_PER_GPU
[stereo_train_abal] val_micro_batch_per_gpu=$VAL_MICRO_BATCH_PER_GPU
[stereo_train_abal] target_batch_per_gpu=$TARGET_BATCH_PER_GPU
[stereo_train_abal] gradient_accumulation_steps=$GRADIENT_ACCUMULATION_STEPS
[stereo_train_abal] effective_batch_per_gpu=$EFFECTIVE_BATCH_PER_GPU
[stereo_train_abal] effective_global_batch=$EFFECTIVE_GLOBAL_BATCH
[stereo_train_abal] enable_validation=$ENABLE_VALIDATION
[stereo_train_abal] resume_checkpoint=${resume_ckpt:-<fresh>}
[stereo_train_abal] resume_state_path=${resume_state_path:-<fresh>}
[stereo_train_abal] wandb_project=$WANDB_PROJECT
[stereo_train_abal] wandb_run_name=$WANDB_RUN_NAME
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
    --max_steps "$MAX_STEPS"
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
    RESOLVED_TRAIN_METADATA_PATH="$(resolve_train_metadata_path)"
    if [[ -n "$RESOLVED_TRAIN_METADATA_PATH" ]]; then
      TRAIN_METADATA_PATH="$RESOLVED_TRAIN_METADATA_PATH"
      require_file "$TRAIN_METADATA_PATH"
    fi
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
    echo "[stereo_train_abal] command: ${TRAIN_CMD[*]} $*"
    "${TRAIN_CMD[@]}" "$@"
    ;;
  print-config)
    RESOLVED_TRAIN_METADATA_PATH="$(resolve_train_metadata_path)"
    if [[ -n "$RESOLVED_TRAIN_METADATA_PATH" ]]; then
      TRAIN_METADATA_PATH="$RESOLVED_TRAIN_METADATA_PATH"
      require_file "$TRAIN_METADATA_PATH"
    fi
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
    RESOLVED_TRAIN_METADATA_PATH="$(resolve_train_metadata_path)"
    if [[ -n "$RESOLVED_TRAIN_METADATA_PATH" ]]; then
      TRAIN_METADATA_PATH="$RESOLVED_TRAIN_METADATA_PATH"
      require_file "$TRAIN_METADATA_PATH"
    fi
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
    echo "[stereo_train_abal] unknown mode: $MODE" >&2
    usage >&2
    exit 2
    ;;
esac
