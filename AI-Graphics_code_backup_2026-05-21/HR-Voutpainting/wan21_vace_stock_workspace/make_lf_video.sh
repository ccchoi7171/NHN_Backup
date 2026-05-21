#!/usr/bin/env bash
set -euo pipefail

INPUT_ROOT=${1:-/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/wan21_vace_stock_workspace/outputs/227x227_to_480x832_wanvace}
OUTPUT_ROOT=${2:-/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/wan21_vace_stock_workspace/outputs/lf_video}
TARGET_W=${TARGET_W:-1920}
TARGET_H=${TARGET_H:-1088}
PRE_SIGMA=${PRE_SIGMA:-0.8}
POST_SIGMA=${POST_SIGMA:-0.8}
SCALE_FLAGS=${SCALE_FLAGS:-bicubic}
CRF=${CRF:-18}
PRESET=${PRESET:-slow}

if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "ERROR: ffmpeg not found" >&2
  exit 1
fi
if ! command -v ffprobe >/dev/null 2>&1; then
  echo "ERROR: ffprobe not found" >&2
  exit 1
fi
if [ ! -d "$INPUT_ROOT" ]; then
  echo "ERROR: input root not found: $INPUT_ROOT" >&2
  exit 1
fi

mkdir -p "$OUTPUT_ROOT"

mapfile -t INPUTS < <(find "$INPUT_ROOT" -type f -name 'output_raw.mp4' | sort)
if [ "${#INPUTS[@]}" -eq 0 ]; then
  echo "No input files found under $INPUT_ROOT" >&2
  exit 1
fi

frame_count() {
  local f=$1
  local cnt
  cnt=$(ffprobe -v error -select_streams v:0 -count_frames \
    -show_entries stream=nb_read_frames -of default=nokey=1:noprint_wrappers=1 "$f" | tr -d '\r') || true
  if [ -n "$cnt" ] && [ "$cnt" != "N/A" ]; then
    printf '%s' "$cnt"
    return 0
  fi
  cnt=$(ffprobe -v error -select_streams v:0 \
    -show_entries stream=nb_frames -of default=nokey=1:noprint_wrappers=1 "$f" | tr -d '\r') || true
  if [ -n "$cnt" ] && [ "$cnt" != "N/A" ]; then
    printf '%s' "$cnt"
    return 0
  fi
  printf 'unknown'
}

fps_value() {
  local f=$1
  ffprobe -v error -select_streams v:0 -show_entries stream=avg_frame_rate \
    -of default=nokey=1:noprint_wrappers=1 "$f" | tr -d '\r'
}

processed=0
verified=0
printf 'INPUT_ROOT=%s\n' "$INPUT_ROOT"
printf 'OUTPUT_ROOT=%s\n' "$OUTPUT_ROOT"
printf 'FILES=%s\n' "${#INPUTS[@]}"

for input in "${INPUTS[@]}"; do
  rel=${input#"$INPUT_ROOT"/}
  rel_dir=$(dirname "$rel")
  out_dir="$OUTPUT_ROOT/$rel_dir"
  out_file="$out_dir/lf_${TARGET_W}x${TARGET_H}.mp4"
  mkdir -p "$out_dir"

  echo "[PROCESS] $input -> $out_file"
  ffmpeg -y -loglevel error -i "$input" \
    -map 0:v:0 -an \
    -vf "gblur=sigma=${PRE_SIGMA},scale=${TARGET_W}:${TARGET_H}:flags=${SCALE_FLAGS},gblur=sigma=${POST_SIGMA}" \
    -c:v libx264 -pix_fmt yuv420p -crf "$CRF" -preset "$PRESET" \
    "$out_file"

  in_frames=$(frame_count "$input")
  out_frames=$(frame_count "$out_file")
  dims=$(ffprobe -v error -select_streams v:0 -show_entries stream=width,height \
    -of csv=p=0:s=x "$out_file" | tr -d '\r')
  fps=$(fps_value "$input")

  if [ "$dims" = "${TARGET_W}x${TARGET_H}" ]; then
    dim_ok=ok
  else
    dim_ok=bad
  fi

  if [ "$in_frames" = "$out_frames" ]; then
    frame_ok=ok
  else
    frame_ok=bad
  fi

  printf '[VERIFY] dims=%s (%s) frames=%s->%s (%s) fps=%s\n' \
    "$dims" "$dim_ok" "$in_frames" "$out_frames" "$frame_ok" "$fps"

  processed=$((processed+1))
  if [ "$dim_ok" = ok ] && [ "$frame_ok" = ok ]; then
    verified=$((verified+1))
  fi
done

echo
printf 'Processed files: %d\n' "$processed"
printf 'Verified files: %d/%d\n' "$verified" "$processed"
printf 'Output mp4 list:\n'
find "$OUTPUT_ROOT" -type f -name '*.mp4' | sort
