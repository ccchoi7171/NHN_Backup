#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting"
TORCHRUN_BIN="/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/miniforge3/envs/ucpe/bin/torchrun"
INFER_PY="$REPO_ROOT/diffsynth/examples/wanvideo_outpaint/inference/infer.py"
CHECKPOINT="$REPO_ROOT/outputs_main/train_wan_outpaint_main_20260508/checkpoint-global-step-8500.pt"
INPUT_ROOT="$REPO_ROOT/infer_output_main/test"
OUTPUT_ROOT="$REPO_ROOT/infer_output_main/output"

mkdir -p "$OUTPUT_ROOT"

run_one() {
  local name="$1"
  local port="$2"
  local video="$INPUT_ROOT/${name}.mp4"
  local caption="$INPUT_ROOT/${name}.txt"
  local out_dir="$OUTPUT_ROOT/${name}"
  local debug_dir="$out_dir/debug"
  local out_video="$out_dir/output_8500.mp4"

  mkdir -p "$debug_dir"

  echo "=================================================="
  echo "Running: $name"
  echo "Video:   $video"
  echo "Prompt:  $caption"
  echo "Output:  $out_video"
  echo "Port:    $port"
  echo "=================================================="

  CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 MASTER_PORT="$port" \
  "$TORCHRUN_BIN" \
    --standalone \
    --nproc_per_node=8 \
    "$INFER_PY" \
    --source_video "$video" \
    --prompt "$(cat "$caption")" \
    --output_path "$out_video" \
    --debug_dir "$debug_dir" \
    --checkpoint_path "$CHECKPOINT" \
    --device cuda \
    --torch_dtype bf16 \
    --num_frames 81 \
    --clip_start 0 \
    --fps 16 \
    --final_canvas_size 1080x1920 \
    --tile_size 512 512 \
    --overlap 128 \
    --tile_batch_size 1 \
    --num_inference_steps 30 \
    --cfg_scale 1.0 \
    --vae_tiled
}

run_one "0Dn9myEcMAM_13_39to311_512_832" 29501
run_one "0EcabtZQN30_37_0to197_512_832" 29502
run_one "0FHdc7ekaus_3_0to672_512_832" 29503
run_one "0KbDkQQb2fs_29_0to276_512_832" 29504
run_one "0PduYccEJ7c_33_0to208_512_832" 29505
