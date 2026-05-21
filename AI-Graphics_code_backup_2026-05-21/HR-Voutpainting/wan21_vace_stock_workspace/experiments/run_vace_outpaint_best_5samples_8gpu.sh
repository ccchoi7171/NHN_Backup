#!/usr/bin/env bash
set -euo pipefail
WS=/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/wan21_vace_stock_workspace
VENV=$WS/.venv
REPO=$WS/DiffSynth-Studio
INPUT_DIR=/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/infer_output_main/test
DATE_TAG=$(date +%Y%m%d_%H%M%S)
OUT_BASE=$WS/outputs/vace_outpaint_best_v5_outside_none_5samples_${DATE_TAG}
mkdir -p "$OUT_BASE/logs" "$OUT_BASE/results_seed1" "$OUT_BASE/aux_seed2"
export PYTHONPATH="$REPO"
export DIFFSYNTH_MODEL_BASE_PATH="$WS/models"
export HF_XET_HIGH_PERFORMANCE=1
source "$VENV/bin/activate"

primary=(
  0Dn9myEcMAM_13_39to311_512_832
  0EcabtZQN30_37_0to197_512_832
  0FHdc7ekaus_3_0to672_512_832
  0KbDkQQb2fs_29_0to276_512_832
  0PduYccEJ7c_33_0to208_512_832
)
aux=(
  0Dn9myEcMAM_13_39to311_512_832
  0EcabtZQN30_37_0to197_512_832
  0FHdc7ekaus_3_0to672_512_832
)

pids=()
for i in "${!primary[@]}"; do
  sample=${primary[$i]}
  gpu=$i
  outdir="$OUT_BASE/results_seed1/$sample"
  log="$OUT_BASE/logs/gpu${gpu}_seed1_${sample}.log"
  mkdir -p "$outdir"
  echo "launch primary gpu=$gpu sample=$sample"
  CUDA_VISIBLE_DEVICES=$gpu python "$WS/experiments/vace_outpaint_variant.py" \
    --input-mp4 "$INPUT_DIR/$sample.mp4" \
    --output-dir "$outdir" \
    --mask-mode outside --ref-mode none \
    --steps 50 --seed 1 >"$log" 2>&1 &
  pids+=("$!")
done
for j in "${!aux[@]}"; do
  sample=${aux[$j]}
  gpu=$((j+5))
  outdir="$OUT_BASE/aux_seed2/$sample"
  log="$OUT_BASE/logs/gpu${gpu}_seed2_${sample}.log"
  mkdir -p "$outdir"
  echo "launch aux gpu=$gpu sample=$sample"
  CUDA_VISIBLE_DEVICES=$gpu python "$WS/experiments/vace_outpaint_variant.py" \
    --input-mp4 "$INPUT_DIR/$sample.mp4" \
    --output-dir "$outdir" \
    --mask-mode outside --ref-mode none \
    --steps 50 --seed 2 >"$log" 2>&1 &
  pids+=("$!")
done

fail=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    fail=1
  fi
done

python - <<'PY' "$OUT_BASE"
import json, subprocess, sys
from pathlib import Path
base = Path(sys.argv[1])
manifest = {"primary": [], "aux": []}
for lane, pattern in [('primary', 'results_seed1/*/result.json'), ('aux', 'aux_seed2/*/result.json')]:
    for result in sorted(base.glob(pattern)):
        data = json.loads(result.read_text())
        boxed = Path(data['boxed_output'])
        probe = subprocess.check_output([
            'ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=width,height,nb_frames','-of','json',str(boxed)
        ], text=True)
        manifest[lane].append({
            'sample': result.parent.name,
            'seed': data['seed'],
            'boxed_output': str(boxed),
            'metrics': data['metrics'],
            'ffprobe': json.loads(probe),
        })
(base / 'manifest.json').write_text(json.dumps(manifest, indent=2))
print(json.dumps(manifest, indent=2))
PY

echo "$OUT_BASE"
exit $fail
