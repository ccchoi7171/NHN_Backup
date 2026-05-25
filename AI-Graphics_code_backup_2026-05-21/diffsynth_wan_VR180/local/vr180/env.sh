#!/usr/bin/env bash
set -euo pipefail

if ! command -v conda >/dev/null 2>&1; then
  if [[ -f /opt/anaconda3/etc/profile.d/conda.sh ]]; then
    # shellcheck disable=SC1091
    source /opt/anaconda3/etc/profile.d/conda.sh
  elif [[ -f "$HOME/.conda/etc/profile.d/conda.sh" ]]; then
    # shellcheck disable=SC1091
    source "$HOME/.conda/etc/profile.d/conda.sh"
  else
    echo "[vr180 env] conda.sh not found" >&2
    return 1
  fi
fi

__vr180_had_u=0
case $- in
  *u*)
    __vr180_had_u=1
    set +u
    ;;
esac
eval "$(conda shell.bash hook)"
conda activate vr180
if (( __vr180_had_u )); then
  set -u
fi

__vr180_repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export DIFFSYNTH_BACKEND_ROOT="${DIFFSYNTH_BACKEND_ROOT:-/data/AI-Graphics/Applications/DiffSynth-Studio}"
if [[ ! -d "$DIFFSYNTH_BACKEND_ROOT" ]]; then
  echo "[vr180 env] missing DiffSynth backend: $DIFFSYNTH_BACKEND_ROOT" >&2
  return 1
fi

export PYTHONPATH="$DIFFSYNTH_BACKEND_ROOT:$__vr180_repo_root${PYTHONPATH:+:$PYTHONPATH}"
export LOCAL_WAN21_MODEL_ROOT="${LOCAL_WAN21_MODEL_ROOT:-/data/AI-Graphics/Stereoscopic/repos/UCPE/models/Wan-AI/Wan2.1-T2V-1.3B}"
export TOKENIZER_PATH="${TOKENIZER_PATH:-$LOCAL_WAN21_MODEL_ROOT/google/umt5-xxl}"
export DIFFSYNTH_SKIP_DOWNLOAD="${DIFFSYNTH_SKIP_DOWNLOAD:-true}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

if [[ -z "${NUM_GPUS:-}" ]] && command -v nvidia-smi >/dev/null 2>&1; then
  __vr180_gpu_count="$(nvidia-smi --list-gpus 2>/dev/null | wc -l | tr -d ' ')"
  if [[ "$__vr180_gpu_count" =~ ^[0-9]+$ ]] && (( __vr180_gpu_count > 0 )); then
    export NUM_GPUS="$__vr180_gpu_count"
  fi
fi

unset __vr180_repo_root
unset __vr180_gpu_count 2>/dev/null || true
unset __vr180_had_u
