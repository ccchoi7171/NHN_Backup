#!/usr/bin/env bash
set -euo pipefail
WS=/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/wan21_vace_stock_workspace
VENV=$WS/.venv
REPO=$WS/DiffSynth-Studio
INPUT_DIR=/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/infer_output_main/test
SAMPLE=${1:-0Dn9myEcMAM_13_39to311_512_832}
DATE_TAG=$(date +%Y%m%d_%H%M%S)
OUT_BASE=$WS/outputs/vace_outpaint_matrix_${SAMPLE}_${DATE_TAG}
mkdir -p "$OUT_BASE/logs"
export PYTHONPATH="$REPO"
export DIFFSYNTH_MODEL_BASE_PATH="$WS/models"
export HF_XET_HIGH_PERFORMANCE=1
source "$VENV/bin/activate"

names=(
  v1_center_canvas
  v2_center_none
  v3_center_crop
  v4_outside_canvas
  v5_outside_none
  v6_outside_crop
  v7_outside_none_soft
  v8_outside_crop_soft
)
args=(
  "--mask-mode center --ref-mode canvas"
  "--mask-mode center --ref-mode none"
  "--mask-mode center --ref-mode crop"
  "--mask-mode outside --ref-mode canvas"
  "--mask-mode outside --ref-mode none"
  "--mask-mode outside --ref-mode crop"
  "--mask-mode outside --ref-mode none --soft-edge"
  "--mask-mode outside --ref-mode crop --soft-edge"
)

pids=()
for i in "${!names[@]}"; do
  name=${names[$i]}
  extra=${args[$i]}
  gpu=$i
  outdir="$OUT_BASE/$name"
  mkdir -p "$outdir"
  log="$OUT_BASE/logs/${name}.log"
  echo "launch gpu=$gpu variant=$name outdir=$outdir"
  CUDA_VISIBLE_DEVICES=$gpu python "$WS/experiments/vace_outpaint_variant.py" \
    --input-mp4 "$INPUT_DIR/$SAMPLE.mp4" \
    --output-dir "$outdir" \
    --steps 30 \
    --seed 1 \
    ${extra} >"$log" 2>&1 &
  pids+=("$!")
done

fail=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    fail=1
  fi
done

python - <<'PY' "$OUT_BASE"
import json, sys
from pathlib import Path
base = Path(sys.argv[1])
rows = []
for result in sorted(base.glob('v*/result.json')):
    data = json.loads(result.read_text())
    rows.append({
        'variant': result.parent.name,
        'mask_mode': data['mask_mode'],
        'ref_mode': data['ref_mode'],
        'soft_edge': data['soft_edge'],
        **data['metrics'],
    })
(base / 'summary.json').write_text(json.dumps(rows, indent=2))
print(json.dumps(rows, indent=2))
if not rows:
    raise SystemExit(1)
PY

echo "$OUT_BASE"
exit $fail
