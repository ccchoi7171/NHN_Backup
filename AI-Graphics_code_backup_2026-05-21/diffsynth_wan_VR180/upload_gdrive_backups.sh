#!/usr/bin/env bash
set -euo pipefail

REMOTE="${REMOTE:-gdrive_personal}"
RCLONE_FLAGS="${RCLONE_FLAGS:--P}"
DRY_RUN="${DRY_RUN:-0}"

DEST_OUTPAINT="${DEST_OUTPAINT:-${REMOTE}:NHN_BackUP/FYC_my/train_wan_outpaint_main_20260508}"
DEST_WAN="${DEST_WAN:-${REMOTE}:NHN_BackUP/Wan_default/wan21-vr180-stereo-cache161to81-lr5e5-mb12}"
DEST_WAN_RAW="${DEST_WAN_RAW:-${REMOTE}:NHN_BackUP/Wan_Raw}"
DEST_WAN_VR180FORMAT="${DEST_WAN_VR180FORMAT:-${REMOTE}:NHN_BackUP/Wan_vr180format}"

OUTPAINT_ITEMS=(
  "/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/outputs_main/train_wan_outpaint_main_20260508/checkpoint-global-step-5000.pt"
  "/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/outputs_main/train_wan_outpaint_main_20260508/checkpoint-global-step-8500.pt"
)

WAN_ITEMS=(
  "/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/diffsynth_wan_VR180/models/wan21_vr180_stereo_cache/wan21-vr180-stereo-cache161to81-lr5e5-mb12/step-1500.state"
  "/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/diffsynth_wan_VR180/models/wan21_vr180_stereo_cache/wan21-vr180-stereo-cache161to81-lr5e5-mb12/step-100.safetensors"
  "/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/diffsynth_wan_VR180/models/wan21_vr180_stereo_cache/wan21-vr180-stereo-cache161to81-lr5e5-mb12/step-200.safetensors"
  "/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/diffsynth_wan_VR180/models/wan21_vr180_stereo_cache/wan21-vr180-stereo-cache161to81-lr5e5-mb12/step-300.safetensors"
  "/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/diffsynth_wan_VR180/models/wan21_vr180_stereo_cache/wan21-vr180-stereo-cache161to81-lr5e5-mb12/step-400.safetensors"
  "/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/diffsynth_wan_VR180/models/wan21_vr180_stereo_cache/wan21-vr180-stereo-cache161to81-lr5e5-mb12/step-500.safetensors"
  "/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/diffsynth_wan_VR180/models/wan21_vr180_stereo_cache/wan21-vr180-stereo-cache161to81-lr5e5-mb12/step-600.safetensors"
  "/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/diffsynth_wan_VR180/models/wan21_vr180_stereo_cache/wan21-vr180-stereo-cache161to81-lr5e5-mb12/step-700.safetensors"
  "/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/diffsynth_wan_VR180/models/wan21_vr180_stereo_cache/wan21-vr180-stereo-cache161to81-lr5e5-mb12/step-800.safetensors"
  "/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/diffsynth_wan_VR180/models/wan21_vr180_stereo_cache/wan21-vr180-stereo-cache161to81-lr5e5-mb12/step-900.safetensors"
  "/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/diffsynth_wan_VR180/models/wan21_vr180_stereo_cache/wan21-vr180-stereo-cache161to81-lr5e5-mb12/step-1000.safetensors"
  "/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/diffsynth_wan_VR180/models/wan21_vr180_stereo_cache/wan21-vr180-stereo-cache161to81-lr5e5-mb12/step-1100.safetensors"
  "/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/diffsynth_wan_VR180/models/wan21_vr180_stereo_cache/wan21-vr180-stereo-cache161to81-lr5e5-mb12/step-1200.safetensors"
  "/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/diffsynth_wan_VR180/models/wan21_vr180_stereo_cache/wan21-vr180-stereo-cache161to81-lr5e5-mb12/step-1300.safetensors"
  "/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/diffsynth_wan_VR180/models/wan21_vr180_stereo_cache/wan21-vr180-stereo-cache161to81-lr5e5-mb12/step-1400.safetensors"
  "/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/diffsynth_wan_VR180/models/wan21_vr180_stereo_cache/wan21-vr180-stereo-cache161to81-lr5e5-mb12/step-1500.safetensors"
)

WAN_RAW_ITEMS=(
  "/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/diffsynth_wan_VR180/models/wan21_vr180_stereo_cache_all/wan21-vr180-stereo-cache-all-lr5e5-mb12-step1500/step-100.safetensors"
  "/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/diffsynth_wan_VR180/models/wan21_vr180_stereo_cache_all/wan21-vr180-stereo-cache-all-lr5e5-mb12-step1500/step-200.safetensors"
  "/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/diffsynth_wan_VR180/models/wan21_vr180_stereo_cache_all/wan21-vr180-stereo-cache-all-lr5e5-mb12-step1500/step-300.safetensors"
  "/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/diffsynth_wan_VR180/models/wan21_vr180_stereo_cache_all/wan21-vr180-stereo-cache-all-lr5e5-mb12-step1500/step-400.safetensors"
  "/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/diffsynth_wan_VR180/models/wan21_vr180_stereo_cache_all/wan21-vr180-stereo-cache-all-lr5e5-mb12-step1500/step-500.safetensors"
  "/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/diffsynth_wan_VR180/models/wan21_vr180_stereo_cache_all/wan21-vr180-stereo-cache-all-lr5e5-mb12-step1500/step-600.safetensors"
  "/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/diffsynth_wan_VR180/models/wan21_vr180_stereo_cache_all/wan21-vr180-stereo-cache-all-lr5e5-mb12-step1500/step-700.safetensors"
  "/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/diffsynth_wan_VR180/models/wan21_vr180_stereo_cache_all/wan21-vr180-stereo-cache-all-lr5e5-mb12-step1500/step-800.safetensors"
  "/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/diffsynth_wan_VR180/models/wan21_vr180_stereo_cache_all/wan21-vr180-stereo-cache-all-lr5e5-mb12-step1500/step-900.safetensors"
  "/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/diffsynth_wan_VR180/models/wan21_vr180_stereo_cache_all/wan21-vr180-stereo-cache-all-lr5e5-mb12-step1500/step-1000.safetensors"
  "/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/diffsynth_wan_VR180/models/wan21_vr180_stereo_cache_all/wan21-vr180-stereo-cache-all-lr5e5-mb12-step1500/step-1100.safetensors"
  "/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/diffsynth_wan_VR180/models/wan21_vr180_stereo_cache_all/wan21-vr180-stereo-cache-all-lr5e5-mb12-step1500/step-1200.safetensors"
)

WAN_VR180FORMAT_ITEMS=(
  "/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/diffsynth_wan_VR180/models/wan21_vr180_stereo_cache_all_abal/wan21-vr180-stereo-cache-all-abal-lr5e5-mb12-step1500/step-100.safetensors"
  "/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/diffsynth_wan_VR180/models/wan21_vr180_stereo_cache_all_abal/wan21-vr180-stereo-cache-all-abal-lr5e5-mb12-step1500/step-200.safetensors"
  "/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/diffsynth_wan_VR180/models/wan21_vr180_stereo_cache_all_abal/wan21-vr180-stereo-cache-all-abal-lr5e5-mb12-step1500/step-300.safetensors"
  "/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/diffsynth_wan_VR180/models/wan21_vr180_stereo_cache_all_abal/wan21-vr180-stereo-cache-all-abal-lr5e5-mb12-step1500/step-400.safetensors"
  "/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/diffsynth_wan_VR180/models/wan21_vr180_stereo_cache_all_abal/wan21-vr180-stereo-cache-all-abal-lr5e5-mb12-step1500/step-500.safetensors"
  "/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/diffsynth_wan_VR180/models/wan21_vr180_stereo_cache_all_abal/wan21-vr180-stereo-cache-all-abal-lr5e5-mb12-step1500/step-600.safetensors"
  "/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/diffsynth_wan_VR180/models/wan21_vr180_stereo_cache_all_abal/wan21-vr180-stereo-cache-all-abal-lr5e5-mb12-step1500/step-700.safetensors"
  "/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/diffsynth_wan_VR180/models/wan21_vr180_stereo_cache_all_abal/wan21-vr180-stereo-cache-all-abal-lr5e5-mb12-step1500/step-800.safetensors"
  "/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/diffsynth_wan_VR180/models/wan21_vr180_stereo_cache_all_abal/wan21-vr180-stereo-cache-all-abal-lr5e5-mb12-step1500/step-900.safetensors"
)

usage() {
  cat <<EOF
Usage:
  $(basename "$0") [all|outpaint|wan|wan_raw|wan_vr180format]

Examples:
  $(basename "$0")
  DRY_RUN=1 $(basename "$0") all
  REMOTE=gdrive_personal RCLONE_FLAGS="-P --checkers 8 --transfers 4" $(basename "$0") wan
  $(basename "$0") wan_raw
  $(basename "$0") wan_vr180format
EOF
}

log() {
  printf '[upload_gdrive_backups] %s\n' "$*"
}

require_cmd() {
  command -v "$1" >/dev/null 2>&1 || {
    printf 'missing command: %s\n' "$1" >&2
    exit 1
  }
}

ensure_remote_dir() {
  local dest="$1"
  if [[ "$DRY_RUN" == "1" ]]; then
    log "DRY_RUN mkdir $dest"
  else
    rclone mkdir "$dest"
  fi
}

copy_item() {
  local src="$1"
  local dest_root="$2"
  local name
  name="$(basename "$src")"

  if [[ ! -e "$src" ]]; then
    printf 'missing source: %s\n' "$src" >&2
    return 1
  fi

  if [[ "$DRY_RUN" == "1" ]]; then
    if [[ -d "$src" ]]; then
      log "DRY_RUN rclone copy $src $dest_root/$name"
    else
      log "DRY_RUN rclone copyto $src $dest_root/$name"
    fi
    return 0
  fi

  if [[ -d "$src" ]]; then
    rclone copy $RCLONE_FLAGS "$src" "$dest_root/$name"
  else
    rclone copyto $RCLONE_FLAGS "$src" "$dest_root/$name"
  fi
}

upload_group() {
  local label="$1"
  local dest="$2"
  shift 2
  local items=("$@")
  local total="${#items[@]}"
  local ok=0
  local fail=0

  log "start group=$label total=$total dest=$dest"
  ensure_remote_dir "$dest"

  for src in "${items[@]}"; do
    log "uploading group=$label item=$(basename "$src")"
    if copy_item "$src" "$dest"; then
      ok=$((ok + 1))
    else
      fail=$((fail + 1))
      printf 'failed: %s\n' "$src" >&2
    fi
  done

  log "done group=$label ok=$ok fail=$fail dest=$dest"
  [[ "$fail" -eq 0 ]]
}

main() {
  local mode="${1:-all}"
  require_cmd rclone

  case "$mode" in
    all)
      upload_group "outpaint" "$DEST_OUTPAINT" "${OUTPAINT_ITEMS[@]}"
      upload_group "wan" "$DEST_WAN" "${WAN_ITEMS[@]}"
      upload_group "wan_raw" "$DEST_WAN_RAW" "${WAN_RAW_ITEMS[@]}"
      upload_group "wan_vr180format" "$DEST_WAN_VR180FORMAT" "${WAN_VR180FORMAT_ITEMS[@]}"
      ;;
    outpaint)
      upload_group "outpaint" "$DEST_OUTPAINT" "${OUTPAINT_ITEMS[@]}"
      ;;
    wan)
      upload_group "wan" "$DEST_WAN" "${WAN_ITEMS[@]}"
      ;;
    wan_raw|raw)
      upload_group "wan_raw" "$DEST_WAN_RAW" "${WAN_RAW_ITEMS[@]}"
      ;;
    wan_vr180format|vr180format)
      upload_group "wan_vr180format" "$DEST_WAN_VR180FORMAT" "${WAN_VR180FORMAT_ITEMS[@]}"
      ;;
    -h|--help|help)
      usage
      ;;
    *)
      printf 'unknown mode: %s\n\n' "$mode" >&2
      usage >&2
      exit 2
      ;;
  esac
}

main "$@"
