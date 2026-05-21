#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting"
DIFFSYNTH_ROOT="$REPO_ROOT/diffsynth"
TORCHRUN_BIN="/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/miniforge3/envs/ucpe/bin/torchrun"
PYTHON_BIN="/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/miniforge3/envs/ucpe/bin/python"
INFER_PY="$DIFFSYNTH_ROOT/examples/wanvideo_outpaint/inference/infer.py"
ANNOTATE_PY="$REPO_ROOT/infer_output_main/annotate_box_from_summary.py"
SAM_CHECKPOINT="$REPO_ROOT/HRVO/models/sam/sam_vit_b_01ec64.pth"
INPUT_ROOT="$REPO_ROOT/infer_output_main/test"
RUN_NAME="base_only_center512_to227_outpaint_832x480_boxed_20260518"
OUTPUT_ROOT="$REPO_ROOT/infer_output_main/$RUN_NAME"
PREPROCESS_ROOT="$OUTPUT_ROOT/preprocessed"
RESULT_ROOT="$OUTPUT_ROOT/results"
export PYTHONPATH="$REPO_ROOT/.vendor_aliases${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p "$PREPROCESS_ROOT" "$RESULT_ROOT"

preprocess_one() {
  local name="$1"
  local input_video="$INPUT_ROOT/${name}.mp4"
  local preprocessed_video="$PREPROCESS_ROOT/${name}_center512_down227_pad240.mp4"

  ffmpeg -y \
    -i "$input_video" \
    -vf "crop=512:512:160:0,scale=227:227:flags=lanczos,pad=240:240:6:6:color=black,fillborders=left=6:right=7:top=6:bottom=7:mode=smear" \
    -an \
    -vcodec libx264 \
    -pix_fmt yuv420p \
    "$preprocessed_video" >/dev/null 2>&1

  echo "$preprocessed_video"
}

run_one() {
  local name="$1"
  local port="$2"
  local caption="$INPUT_ROOT/${name}.txt"
  local out_dir="$RESULT_ROOT/${name}"
  local debug_dir="$out_dir/debug"
  local raw_video="$out_dir/output_488x832_raw.mp4"
  local boxed_video="$out_dir/output_832x480_boxed.mp4"
  local preprocessed_video

  mkdir -p "$out_dir" "$debug_dir"
  preprocessed_video="$(preprocess_one "$name")"

  echo "=================================================="
  echo "Running:       $name"
  echo "Preprocessed:  $preprocessed_video"
  echo "Prompt file:   $caption"
  echo "Raw output:    $raw_video"
  echo "Final output:  $boxed_video"
  echo "Port:          $port"
  echo "GPUs:          0,1,2,3,4,5,6,7"
  echo "=================================================="

  (
    cd "$DIFFSYNTH_ROOT"
    CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 MASTER_PORT="$port" \
    "$TORCHRUN_BIN" \
      --standalone \
      --nproc_per_node=8 \
      "$INFER_PY" \
      --source_video "$preprocessed_video" \
      --prompt "$(cat "$caption")" \
      --output_path "$raw_video" \
      --debug_dir "$debug_dir" \
      --sam_checkpoint_path "$SAM_CHECKPOINT" \
      --device cuda \
      --torch_dtype bf16 \
      --num_frames 81 \
      --clip_start 0 \
      --fps 16 \
      --final_canvas_size 488x832 \
      --canvas_size 368x544 \
      --canvas_size 496x832 \
      --tile_size 240 320 \
      --overlap 128 \
      --tile_batch_size 2 \
      --num_inference_steps 30 \
      --cfg_scale 1.0 \
      --vae_tiled \
      --distributed_timeout_minutes 120
  )

  "$PYTHON_BIN" "$ANNOTATE_PY" \
    --input_video "$raw_video" \
    --summary_json "${raw_video}.json" \
    --output_video "$boxed_video" \
    --manual_crop_top 4 \
    --manual_crop_bottom 4 \
    --box_thickness 4 \
    --inner_top 6 \
    --inner_left 6 \
    --inner_height 227 \
    --inner_width 227 \
    --metadata_out "$out_dir/output_832x480_boxed.box.json"

  ffprobe -v error -select_streams v:0 -show_entries stream=width,height,nb_frames,r_frame_rate -of json "$preprocessed_video" > "$out_dir/preprocessed_probe.json"
  ffprobe -v error -select_streams v:0 -show_entries stream=width,height,nb_frames,r_frame_rate -of json "$raw_video" > "$out_dir/raw_probe.json"
  ffprobe -v error -select_streams v:0 -show_entries stream=width,height,nb_frames,r_frame_rate -of json "$boxed_video" > "$out_dir/final_probe.json"
}

run_one "0Dn9myEcMAM_13_39to311_512_832" 29601
run_one "0EcabtZQN30_37_0to197_512_832" 29602
run_one "0FHdc7ekaus_3_0to672_512_832" 29603
run_one "0KbDkQQb2fs_29_0to276_512_832" 29604
run_one "0PduYccEJ7c_33_0to208_512_832" 29605
