CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
HF_HUB_OFFLINE=1 \
DIFFSYNTH_SKIP_DOWNLOAD=true \
/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/miniforge3/envs/ucpe/bin/python -m torch.distributed.run --nproc_per_node=8 \
examples/wanvideo_outpaint/inference/infer.py \
  --source_video /NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/wancanvas_infer_output/input/06_anchor_window_896x1264.mp4 \
  --prompt "$(cat /NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/outputs/preflight/inspect/train_row0000_seed7/prompt.txt)" \
  --output_path /NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/wancanvas_infer_output/run_anchor896x1264_to_1152x2048_30step/output_1152x2048_30steps.mp4 \
  --debug_dir /NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/wancanvas_infer_output/run_anchor896x1264_to_1152x2048_30step/debug \
  --model_path /NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/diffsynth/models/Wan-AI/Wan2.1-T2V-1.3B/diffusion_pytorch_model.safetensors \
  --model_path /NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/diffsynth/models/Wan-AI/Wan2.1-T2V-1.3B/models_t5_umt5-xxl-enc-bf16.pth \
  --model_path /NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/diffsynth/models/Wan-AI/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth \
  --tokenizer_path /NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/diffsynth/models/Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl \
  --device cuda \
  --torch_dtype bf16 \
  --num_frames 81 \
  --seed 0 \
  --final_canvas_size 1152x2048 \
  --tile_size 512 512 \
  --overlap 128 \
  --tile_batch_size 1 \
  --num_inference_steps 30 \
  --cfg_scale 1.0 \
  --disable_skip_empty_tiles \
  --vae_tiled
