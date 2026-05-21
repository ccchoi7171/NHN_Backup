#!/usr/bin/env bash
set -euo pipefail

SRC="/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/infer_output_main/test/0Dn9myEcMAM_13_39to311_512_832.mp4"
OUT="/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/infer_output_main/output/0Dn9myEcMAM_13_39to311_512_832_1432x2560/output.mp4"
DBG="/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/infer_output_main/output/0Dn9myEcMAM_13_39to311_512_832_1432x2560/debug"
CKPT="/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/outputs_main/train_wan_outpaint_main_20260508/checkpoint-global-step-5000.pt"

PROMPT="The video is a news segment featuring a man in a suit and glasses. The man is bald and has a beard. He is speaking on a television show. The show is on NBC News. The man is talking about a political race. He says that he is just born to be in the presidential race. The show is discussing the news that Beto O'Rourke has jumped into the presidential race. The man is the main focus of the video. The background is blurred, but it appears to be a studio setting. The man is sitting down and is the only person visible in the video. The video is a standard news segment with a clear focus on the man and his statement about the presidential race."

test -f "$SRC" || { echo "missing source: $SRC"; exit 1; }
test -f "$CKPT" || { echo "missing checkpoint: $CKPT"; exit 1; }

mkdir -p "$(dirname "$OUT")"
mkdir -p "$DBG"

CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 MASTER_PORT=29521 \
/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/miniforge3/envs/ucpe/bin/torchrun \
  --standalone \
  --nproc_per_node=8 \
  /NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/diffsynth/examples/wanvideo_outpaint/inference/infer.py \
  --source_video "$SRC" \
  --prompt "$PROMPT" \
  --output_path "$OUT" \
  --debug_dir "$DBG" \
  --checkpoint_path "$CKPT" \
  --device cuda \
  --torch_dtype bf16 \
  --num_frames 81 \
  --clip_start 0 \
  --fps 16 \
  --final_canvas_size 1432x2560 \
  --tile_size 512 512 \
  --overlap 128 \
  --tile_batch_size 1 \
  --num_inference_steps 30 \
  --cfg_scale 1.0 \
  --vae_tiled
