#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
from typing import List, Tuple

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import torch

from diffsynth.pipelines.wan_video import ModelConfig, WanVideoPipeline
from diffsynth.utils.data import save_video

NEGATIVE_PROMPT = (
    "oversaturated colors, overexposed, static, blurry details, subtitles, style, artwork, "
    "painting, still image, overall gray tone, worst quality, low quality, JPEG compression artifacts, "
    "ugly, malformed, extra fingers, poorly drawn hands, poorly drawn face, deformed, disfigured, malformed limbs, "
    "fused fingers, frozen frame, cluttered background, three legs, crowd in background, walking backwards"
)


def build_model_configs(model_id: str, download_source: str):
    model_configs = [
        ModelConfig(model_id=model_id, origin_file_pattern="diffusion_pytorch_model*.safetensors", download_source=download_source),
        ModelConfig(model_id=model_id, origin_file_pattern="models_t5_umt5-xxl-enc-bf16.pth", download_source=download_source),
        ModelConfig(model_id=model_id, origin_file_pattern="Wan2.1_VAE.pth", download_source=download_source),
    ]
    tokenizer_config = ModelConfig(
        model_id="Wan-AI/Wan2.1-T2V-1.3B",
        origin_file_pattern="google/umt5-xxl/",
        download_source=download_source,
    )
    return model_configs, tokenizer_config


def read_video_frames(mp4_path: Path) -> List[Image.Image]:
    reader = imageio.get_reader(str(mp4_path))
    try:
        frames = [Image.fromarray(frame).convert("RGB") for frame in reader]
    finally:
        reader.close()
    return frames


def center_crop_square(frame: Image.Image, size: int = 512) -> Image.Image:
    w, h = frame.size
    left = (w - size) // 2
    top = (h - size) // 2
    return frame.crop((left, top, left + size, top + size))


def paste_box_coords(canvas_w=832, canvas_h=480, box_w=227, box_h=227) -> Tuple[int, int, int, int]:
    x0 = (canvas_w - box_w) // 2
    y0 = (canvas_h - box_h) // 2
    return x0, y0, x0 + box_w, y0 + box_h


def make_feather_mask(size: Tuple[int, int], box: Tuple[int, int, int, int], feather: int) -> Image.Image:
    mask = Image.new("L", size, 0)
    ImageDraw.Draw(mask).rectangle((box[0], box[1], box[2] - 1, box[3] - 1), fill=255)
    if feather > 0:
        mask = mask.filter(ImageFilter.GaussianBlur(radius=feather))
    return mask


def preprocess_frames(frames: List[Image.Image], out_w=832, out_h=480, ds=227, mask_mode="outside", ref_mode="none", soft_edge=False, feather=12):
    x0, y0, x1, y1 = paste_box_coords(out_w, out_h, ds, ds)
    box = {"x0": x0, "y0": y0, "x1": x1, "y1": y1, "w": ds, "h": ds}
    control_frames, mask_frames = [], []
    crop_frames = []
    softmask = make_feather_mask((out_w, out_h), (x0, y0, x1, y1), feather if soft_edge else 0)
    for frame in frames:
        crop = center_crop_square(frame, 512).resize((ds, ds), Image.Resampling.LANCZOS)
        crop_frames.append(crop)
        canvas = Image.new("RGB", (out_w, out_h), (0, 0, 0))
        if soft_edge:
            patch_canvas = Image.new("RGB", (out_w, out_h), (0, 0, 0))
            patch_canvas.paste(crop, (x0, y0))
            canvas = Image.composite(patch_canvas, canvas, softmask)
        else:
            canvas.paste(crop, (x0, y0))

        mask = Image.new("RGB", (out_w, out_h), (0, 0, 0))
        draw = ImageDraw.Draw(mask)
        if mask_mode == "center":
            draw.rectangle((x0, y0, x1 - 1, y1 - 1), fill=(255, 255, 255))
        elif mask_mode == "outside":
            draw.rectangle((0, 0, out_w - 1, out_h - 1), fill=(255, 255, 255))
            draw.rectangle((x0, y0, x1 - 1, y1 - 1), fill=(0, 0, 0))
        elif mask_mode == "none":
            mask = None
        else:
            raise ValueError(f"unknown mask_mode={mask_mode}")
        control_frames.append(canvas)
        mask_frames.append(mask)

    reference_image = None
    if ref_mode == "none":
        reference_image = None
    elif ref_mode == "canvas":
        reference_image = control_frames[0]
    elif ref_mode == "crop":
        reference_image = center_crop_square(frames[0], 512).resize((out_w, out_h), Image.Resampling.LANCZOS)
    else:
        raise ValueError(f"unknown ref_mode={ref_mode}")

    if mask_mode == "none":
        mask_frames = None
    return control_frames, mask_frames, reference_image, box, crop_frames[0]


def draw_red_box(frames: List[Image.Image], box: dict, line_width: int = 4) -> List[Image.Image]:
    boxed = []
    coords = (box["x0"], box["y0"], box["x1"] - 1, box["y1"] - 1)
    for frame in frames:
        img = frame.copy()
        draw = ImageDraw.Draw(img)
        for i in range(line_width):
            draw.rectangle((coords[0] - i, coords[1] - i, coords[2] + i, coords[3] + i), outline=(255, 0, 0))
        boxed.append(img)
    return boxed


def load_prompt(txt_path: Path) -> str:
    text = txt_path.read_text(encoding="utf-8").strip()
    return text if text else "A coherent natural video continuation around the visible center patch."


def save_frame0_png(video_path: Path, out_png: Path):
    reader = imageio.get_reader(str(video_path))
    try:
        frame0 = Image.fromarray(reader.get_data(0)).convert("RGB")
    finally:
        reader.close()
    frame0.save(out_png)


def compute_metrics(video_frames: List[Image.Image], control_frames: List[Image.Image], box: dict):
    vf = np.stack([np.array(f).astype(np.float32) for f in video_frames], axis=0)
    cf = np.stack([np.array(f).astype(np.float32) for f in control_frames], axis=0)
    mask = np.ones(vf.shape[1:3], dtype=bool)
    mask[box["y0"]:box["y1"], box["x0"]:box["x1"]] = False
    outside = vf[:, mask]
    outside_control = cf[:, mask]
    inside = vf[:, ~mask]
    inside_control = cf[:, ~mask]
    metrics = {
        "outside_mean_intensity": float(outside.mean()),
        "outside_nonblack_ratio": float((outside > 16).any(axis=-1).mean()),
        "outside_absdiff_from_control": float(np.abs(outside - outside_control).mean()),
        "inside_absdiff_from_control": float(np.abs(inside - inside_control).mean()),
    }
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-mp4", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--model-id", default="Wan-AI/Wan2.1-VACE-1.3B")
    ap.add_argument("--download-source", default="huggingface", choices=["huggingface", "modelscope"])
    ap.add_argument("--mask-mode", default="outside", choices=["center", "outside", "none"])
    ap.add_argument("--ref-mode", default="none", choices=["none", "canvas", "crop"])
    ap.add_argument("--soft-edge", action="store_true")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--cfg", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--width", type=int, default=832)
    ap.add_argument("--num-frames", type=int, default=81)
    ap.add_argument("--ds", type=int, default=227)
    args = ap.parse_args()

    prompt = load_prompt(args.input_mp4.with_suffix('.txt'))
    frames = read_video_frames(args.input_mp4)[:args.num_frames]
    control_frames, mask_frames, reference_image, box, crop0 = preprocess_frames(
        frames,
        out_w=args.width,
        out_h=args.height,
        ds=args.ds,
        mask_mode=args.mask_mode,
        ref_mode=args.ref_mode,
        soft_edge=args.soft_edge,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_video(control_frames, str(args.output_dir / 'control.mp4'), fps=15, quality=5)
    control_frames[0].save(args.output_dir / 'control_frame0.png')
    crop0.save(args.output_dir / 'crop0_227.png')
    if mask_frames is not None:
        save_video(mask_frames, str(args.output_dir / 'mask.mp4'), fps=15, quality=5)
        mask_frames[0].save(args.output_dir / 'mask_frame0.png')
    if reference_image is not None:
        reference_image.save(args.output_dir / 'reference.png')
    (args.output_dir / 'prompt.txt').write_text(prompt, encoding='utf-8')

    model_configs, tokenizer_config = build_model_configs(args.model_id, args.download_source)
    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device='cuda',
        model_configs=model_configs,
        tokenizer_config=tokenizer_config,
        redirect_common_files=False,
    )

    video = pipe(
        prompt=prompt,
        negative_prompt=NEGATIVE_PROMPT,
        vace_video=control_frames,
        vace_video_mask=mask_frames,
        vace_reference_image=reference_image,
        vace_scale=1.0,
        seed=args.seed,
        cfg_scale=args.cfg,
        num_inference_steps=args.steps,
        num_frames=args.num_frames,
        height=args.height,
        width=args.width,
        tiled=True,
    )
    raw_path = args.output_dir / 'output_raw.mp4'
    boxed_path = args.output_dir / 'output_boxed.mp4'
    save_video(video, str(raw_path), fps=15, quality=5)
    boxed = draw_red_box(video, box, line_width=4)
    save_video(boxed, str(boxed_path), fps=15, quality=5)
    video[0].save(args.output_dir / 'output_raw_frame0.png')
    boxed[0].save(args.output_dir / 'output_boxed_frame0.png')
    metrics = compute_metrics(video, control_frames, box)
    meta = {
        'input_mp4': str(args.input_mp4),
        'prompt': prompt,
        'mask_mode': args.mask_mode,
        'ref_mode': args.ref_mode,
        'soft_edge': args.soft_edge,
        'steps': args.steps,
        'cfg': args.cfg,
        'seed': args.seed,
        'height': args.height,
        'width': args.width,
        'num_frames': args.num_frames,
        'ds': args.ds,
        'box': box,
        'metrics': metrics,
        'raw_output': str(raw_path),
        'boxed_output': str(boxed_path),
    }
    (args.output_dir / 'result.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    print(json.dumps(meta, indent=2))

if __name__ == '__main__':
    main()
