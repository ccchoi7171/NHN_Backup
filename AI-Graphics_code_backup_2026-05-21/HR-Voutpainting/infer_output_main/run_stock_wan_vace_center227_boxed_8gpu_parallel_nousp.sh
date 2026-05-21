#!/usr/bin/env bash
set -euo pipefail

REPO=/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting
VENV="$REPO/.venv_wan_vace"
DIFFSYNTH_ROOT="$REPO/diffsynth"
SCRIPT="$REPO/infer_output_main/stock_wan_vace_center227_boxed.py"
INPUT_DIR="$REPO/infer_output_main/test"
DATE_TAG=$(date +%Y%m%d)
OUTPUT_DIR="$REPO/infer_output_main/stock_wan_vace_center512_to227_outpaint_832x480_boxed_nousp_${DATE_TAG}"
LOG_DIR="$OUTPUT_DIR/logs"
mkdir -p "$LOG_DIR"

source "$VENV/bin/activate"
export PYTHONPATH="$DIFFSYNTH_ROOT:${PYTHONPATH:-}"
export DIFFSYNTH_MODEL_BASE_PATH="$DIFFSYNTH_ROOT/models"
export HF_XET_HIGH_PERFORMANCE=1
export OMP_NUM_THREADS=1

cd "$REPO"

echo "[1/2] predownload assets"
python "$SCRIPT" \
  --input-dir "$INPUT_DIR" \
  --output-dir "$OUTPUT_DIR" \
  --download-source huggingface \
  --predownload-only \
  2>&1 | tee "$LOG_DIR/predownload.log"

echo "[2/2] launch per-GPU no-USP jobs"
PRIMARY_SAMPLES=(
  0Dn9myEcMAM_13_39to311_512_832
  0EcabtZQN30_37_0to197_512_832
  0FHdc7ekaus_3_0to672_512_832
  0KbDkQQb2fs_29_0to276_512_832
  0PduYccEJ7c_33_0to208_512_832
)
AUX_SAMPLES=(
  0Dn9myEcMAM_13_39to311_512_832
  0EcabtZQN30_37_0to197_512_832
  0FHdc7ekaus_3_0to672_512_832
)

pids=()
for idx in "${!PRIMARY_SAMPLES[@]}"; do
  gpu="$idx"
  sample="${PRIMARY_SAMPLES[$idx]}"
  log="$LOG_DIR/gpu${gpu}_primary_${sample}.log"
  out="$OUTPUT_DIR/results_seed1"
  echo "launch primary gpu=$gpu sample=$sample"
  CUDA_VISIBLE_DEVICES="$gpu" python "$SCRIPT" \
    --input-dir "$INPUT_DIR" \
    --output-dir "$out" \
    --download-source huggingface \
    --samples "$sample" \
    --seed 1 \
    --steps 50 \
    > "$log" 2>&1 &
  pids+=("$!")
done

for idx in "${!AUX_SAMPLES[@]}"; do
  gpu=$((idx + 5))
  sample="${AUX_SAMPLES[$idx]}"
  log="$LOG_DIR/gpu${gpu}_aux_${sample}.log"
  out="$OUTPUT_DIR/aux_seed2"
  echo "launch aux gpu=$gpu sample=$sample"
  CUDA_VISIBLE_DEVICES="$gpu" python "$SCRIPT" \
    --input-dir "$INPUT_DIR" \
    --output-dir "$out" \
    --download-source huggingface \
    --samples "$sample" \
    --seed 2 \
    --steps 50 \
    > "$log" 2>&1 &
  pids+=("$!")
done

fail=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    fail=1
  fi
done

if [[ "$fail" -ne 0 ]]; then
  echo "one or more jobs failed; inspect $LOG_DIR" >&2
  exit 1
fi

echo "done -> $OUTPUT_DIR"
