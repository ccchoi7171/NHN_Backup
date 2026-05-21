#!/usr/bin/env bash
set -euo pipefail

REPO=/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting
DIFFSYNTH_ROOT="$REPO/diffsynth"
VENV="$REPO/.venv_wan_vace"
INPUT_DIR="$REPO/infer_output_main/test"
DATE_TAG=$(date +%Y%m%d)
OUTPUT_DIR="$REPO/infer_output_main/stock_wan_vace_center512_to227_outpaint_832x480_boxed_${DATE_TAG}"
SCRIPT="$REPO/infer_output_main/stock_wan_vace_center227_boxed.py"
LOG_DIR="$OUTPUT_DIR/logs"
mkdir -p "$LOG_DIR"

source "$VENV/bin/activate"
export PYTHONPATH="$DIFFSYNTH_ROOT:${PYTHONPATH:-}"
export DIFFSYNTH_MODEL_BASE_PATH="$DIFFSYNTH_ROOT/models"
export HF_HUB_ENABLE_HF_TRANSFER=1
export OMP_NUM_THREADS=1

cd "$REPO"

echo "[1/3] predownload assets"
python "$SCRIPT" \
  --input-dir "$INPUT_DIR" \
  --output-dir "$OUTPUT_DIR" \
  --download-source huggingface \
  --predownload-only \
  2>&1 | tee "$LOG_DIR/predownload.log"

echo "[2/3] dry-run single sample import/preprocess check"
CUDA_VISIBLE_DEVICES=0 python -m torch.distributed.run --standalone --nproc_per_node=1 "$SCRIPT" \
  --input-dir "$INPUT_DIR" \
  --output-dir "$OUTPUT_DIR/dryrun_one_sample" \
  --download-source huggingface \
  --limit 1 \
  --steps 1 \
  2>&1 | tee "$LOG_DIR/dryrun_one_sample.log"

echo "[3/3] 8-GPU stock Wan VACE run"
python -m torch.distributed.run --standalone --nproc_per_node=8 "$SCRIPT" \
  --input-dir "$INPUT_DIR" \
  --output-dir "$OUTPUT_DIR/results" \
  --download-source huggingface \
  --steps 50 \
  2>&1 | tee "$LOG_DIR/torchrun_8gpu.log"

echo "done -> $OUTPUT_DIR"
