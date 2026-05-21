#!/usr/bin/env bash
set -euo pipefail

INPUT_ROOT="${INPUT_ROOT:-outputs/227x227_to_480x832_wanvace}"
TARGET_W="${TARGET_W:-1920}"
TARGET_H="${TARGET_H:-1088}"
SIGMA="${SIGMA:-40}"
SCALE_FLAGS="${SCALE_FLAGS:-bicubic}"
CRF="${CRF:-18}"
PRESET="${PRESET:-slow}"
PARALLEL="${PARALLEL:-4}"
OUT_NAME="${OUT_NAME:-global_lf_1920x1088_gblur40.mp4}"

export TARGET_W TARGET_H SIGMA SCALE_FLAGS CRF PRESET OUT_NAME

mapfile -d '' INPUTS < <(find "$INPUT_ROOT" -type f -name 'output_raw.mp4' -print0 | sort -z)
COUNT=${#INPUTS[@]}
if [[ "$COUNT" -eq 0 ]]; then
  echo "No output_raw.mp4 files found under $INPUT_ROOT" >&2
  exit 1
fi

echo "[config] input_root=$INPUT_ROOT target=${TARGET_W}x${TARGET_H} sigma=$SIGMA scale_flags=$SCALE_FLAGS parallel=$PARALLEL out_name=$OUT_NAME"
echo "[count] $COUNT"

printf '%s\0' "${INPUTS[@]}" | xargs -0 -n 1 -P "$PARALLEL" -I '{}' bash -c '
  input="$1"
  dir=$(dirname "$input")
  output="$dir/$OUT_NAME"
  echo "[process] $input -> $output"
  ffmpeg -y -hide_banner -loglevel error -i "$input" \
    -vf "scale=${TARGET_W}:${TARGET_H}:flags=${SCALE_FLAGS},gblur=sigma=${SIGMA}" \
    -an -c:v libx264 -pix_fmt yuv420p -crf "$CRF" -preset "$PRESET" \
    "$output"
' _ '{}'

echo "[done] generated $COUNT files"
