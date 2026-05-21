#!/usr/bin/env bash
set -euo pipefail
WS=/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/wan21_vace_stock_workspace
LOGBASE=${1:?logbase required}
mkdir -p "$LOGBASE/logs"
SAMPLES=(
  0EcabtZQN30_37_0to197_512_832
  0FHdc7ekaus_3_0to672_512_832
  0KbDkQQb2fs_29_0to276_512_832
  0PduYccEJ7c_33_0to208_512_832
)
GPUS=(1 2 3 4)
PIDS=()
for i in "${!SAMPLES[@]}"; do
  sample=${SAMPLES[$i]}
  gpu=${GPUS[$i]}
  log="$LOGBASE/logs/gpu${gpu}_${sample}.log"
  echo "launch gpu=$gpu sample=$sample" | tee -a "$LOGBASE/launch.log"
  "$WS/experiments/run_vace_512_to_1920x1080_one.sh" "$sample" 30 1 "$gpu" >"$log" 2>&1 &
  PIDS+=("$!")
done
fail=0
for pid in "${PIDS[@]}"; do
  if ! wait "$pid"; then fail=1; fi
done
exit $fail
