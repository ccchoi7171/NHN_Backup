#!/usr/bin/env bash
set -euo pipefail
WS=/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/wan21_vace_stock_workspace
VENV=$WS/.venv
REPO=$WS/DiffSynth-Studio
INPUT_DIR=/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/infer_output_main/test
SAMPLE=${1:-0Dn9myEcMAM_13_39to311_512_832}
STEPS=${2:-30}
SEED=${3:-1}
GPU=${4:-0}
DATE_TAG=$(date +%Y%m%d_%H%M%S)
OUT_BASE=$WS/outputs/vace_512_to_1920x1080_${SAMPLE}_steps${STEPS}_seed${SEED}_${DATE_TAG}
RAW_DIR=$OUT_BASE/internal_1920x1088
FINAL_DIR=$OUT_BASE/final_1920x1080
mkdir -p "$RAW_DIR" "$FINAL_DIR"
export PYTHONPATH="$REPO"
export DIFFSYNTH_MODEL_BASE_PATH="$WS/models"
export HF_XET_HIGH_PERFORMANCE=1
source "$VENV/bin/activate"

CUDA_VISIBLE_DEVICES=$GPU python "$WS/experiments/vace_outpaint_variant.py" \
  --input-mp4 "$INPUT_DIR/$SAMPLE.mp4" \
  --output-dir "$RAW_DIR" \
  --mask-mode outside --ref-mode none \
  --height 1088 --width 1920 --ds 512 \
  --steps "$STEPS" --seed "$SEED"

# crop internal 1920x1088 -> final 1920x1080 by removing 4px top/bottom
for vid in control.mp4 mask.mp4 output_raw.mp4 output_boxed.mp4; do
  if [ -f "$RAW_DIR/$vid" ]; then
    ffmpeg -y -loglevel error -i "$RAW_DIR/$vid" -vf 'crop=1920:1080:0:4' -an "$FINAL_DIR/${vid%.mp4}_1920x1080.mp4"
  fi
done

python - <<'PY' "$RAW_DIR" "$FINAL_DIR"
import json, sys
from pathlib import Path
from PIL import Image
raw = Path(sys.argv[1])
final = Path(sys.argv[2])
for name in ['control_frame0.png','mask_frame0.png','output_raw_frame0.png','output_boxed_frame0.png','reference.png']:
    p = raw / name
    if p.exists():
        img = Image.open(p).convert('RGB')
        img = img.crop((0,4,1920,1084))
        img.save(final / name.replace('.png','_1920x1080.png'))
res = json.loads((raw / 'result.json').read_text())
box = res['box'].copy()
box['y0'] -= 4
box['y1'] -= 4
final_res = {
    'source_internal_result': str(raw / 'result.json'),
    'internal_canvas': {'width': 1920, 'height': 1088},
    'final_canvas': {'width': 1920, 'height': 1080},
    'crop': {'left':0,'top':4,'width':1920,'height':1080},
    'final_box': box,
    'steps': res['steps'],
    'seed': res['seed'],
    'mask_mode': res['mask_mode'],
    'ref_mode': res['ref_mode'],
    'boxed_output_final': str(final / 'output_boxed_1920x1080.mp4'),
    'raw_output_final': str(final / 'output_raw_1920x1080.mp4')
}
(final / 'result_final_1920x1080.json').write_text(json.dumps(final_res, indent=2), encoding='utf-8')
PY

ffprobe -v error -select_streams v:0 -show_entries stream=width,height,nb_frames -of json "$RAW_DIR/output_boxed.mp4" > "$OUT_BASE/ffprobe_internal.json"
ffprobe -v error -select_streams v:0 -show_entries stream=width,height,nb_frames -of json "$FINAL_DIR/output_boxed_1920x1080.mp4" > "$OUT_BASE/ffprobe_final.json"
cat "$OUT_BASE/ffprobe_internal.json"
cat "$OUT_BASE/ffprobe_final.json"
echo "$OUT_BASE"
