#!/usr/bin/env bash
set -euo pipefail

TEST_DIR="${TEST_DIR:-test}"
TARGET_W="${TARGET_W:-1920}"
TARGET_H="${TARGET_H:-1088}"
VIRTUAL_W="${VIRTUAL_W:-832}"
VIRTUAL_H="${VIRTUAL_H:-480}"
CROP_Y="${CROP_Y:-16}"
SIGMA="${SIGMA:-40}"
PARALLEL="${PARALLEL:-5}"
CRF="${CRF:-18}"
PRESET="${PRESET:-slow}"
OUT_SUFFIX="${OUT_SUFFIX:-_lf_1920x1088_virtual832x480_gblur40.mp4}"

export TARGET_W TARGET_H VIRTUAL_W VIRTUAL_H CROP_Y SIGMA CRF PRESET OUT_SUFFIX
mapfile -d '' INPUTS < <(find "$TEST_DIR" -maxdepth 1 -type f -name '*.mp4' -print0 | sort -z)
COUNT=${#INPUTS[@]}
if [[ "$COUNT" -eq 0 ]]; then
  echo "No mp4 files found under $TEST_DIR" >&2
  exit 1
fi

echo "[config] test_dir=$TEST_DIR target=${TARGET_W}x${TARGET_H} virtual=${VIRTUAL_W}x${VIRTUAL_H} crop_y=$CROP_Y sigma=$SIGMA parallel=$PARALLEL"
echo "[count] $COUNT"

printf '%s\0' "${INPUTS[@]}" | xargs -0 -I '{}' -P "$PARALLEL" bash -c '
  input="$1"
  stem="${input%.mp4}"
  output="${stem}${OUT_SUFFIX}"
  echo "[process] $input -> $output"
  ffmpeg -y -hide_banner -loglevel error -i "$input" \
    -vf "crop=${VIRTUAL_W}:${VIRTUAL_H}:0:${CROP_Y},scale=${TARGET_W}:${TARGET_H}:flags=bicubic,scale=${VIRTUAL_W}:${VIRTUAL_H}:flags=area,scale=${TARGET_W}:${TARGET_H}:flags=bicubic,gblur=sigma=${SIGMA}" \
    -an -c:v libx264 -pix_fmt yuv420p -crf "$CRF" -preset "$PRESET" \
    "$output"
' _ '{}'

echo "[done] generated $COUNT files"
