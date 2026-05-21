#!/usr/bin/env python3
import argparse
import json
import os
from pathlib import Path
from typing import List, Tuple

import imageio.v2 as imageio
from PIL import Image, ImageDraw
import torch
import torch.distributed as dist

from diffsynth.utils.data import save_video
from diffsynth.pipelines.wan_video import WanVideoPipeline, ModelConfig

NEGATIVE_PROMPT = (
    "oversaturated colors, overexposed, static, blurry details, subtitles, style, artwork, "
    "painting, still image, overall gray tone, worst quality, low quality, JPEG compression artifacts, "
    "ugly, malformed, extra fingers, poorly drawn hands, poorly drawn face, deformed, disfigured, malformed limbs, "
    "fused fingers, frozen frame, cluttered background, three legs, crowd in background, walking backwards"
)


def is_rank0() -> bool:
    return (not dist.is_available()) or (not dist.is_initialized()) or dist.get_rank() == 0


def log(msg: str):
    prefix = f"[rank {dist.get_rank()}] " if dist.is_available() and dist.is_initialized() else ""
    print(prefix + msg, flush=True)


def build_model_configs(model_id: str, download_source: str) -> tuple[list[ModelConfig], ModelConfig]:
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


def predownload(model_id: str, download_source: str):
    model_configs, tokenizer_config = build_model_configs(model_id, download_source)
    for cfg in [*model_configs, tokenizer_config]:
        cfg.download_if_necessary()
        print(f"downloaded_or_found: model_id={cfg.model_id} pattern={cfg.origin_file_pattern} path={cfg.path}", flush=True)


def read_video_frames(mp4_path: Path) -> List[Image.Image]:
    reader = imageio.get_reader(str(mp4_path))
    try:
        frames = [Image.fromarray(frame).convert("RGB") for frame in reader]
    finally:
        reader.close()
    return frames


def center_crop_square(frame: Image.Image, size: int = 512) -> Image.Image:
    w, h = frame.size
    if h < size or w < size:
        raise ValueError(f"frame too small for {size}x{size} crop: got {(w, h)}")
    left = (w - size) // 2
    top = (h - size) // 2
    return frame.crop((left, top, left + size, top + size))


def paste_box_coords(canvas_w=832, canvas_h=480, box_w=227, box_h=227) -> Tuple[int, int, int, int]:
    x0 = (canvas_w - box_w) // 2
    y0 = (canvas_h - box_h) // 2
    return x0, y0, x0 + box_w, y0 + box_h


def preprocess_frames(frames: List[Image.Image], out_w=832, out_h=480, ds=227):
    x0, y0, x1, y1 = paste_box_coords(out_w, out_h, ds, ds)
    control_frames = []
    mask_frames = []
    for frame in frames:
        crop = center_crop_square(frame, 512).resize((ds, ds), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (out_w, out_h), (0, 0, 0))
        canvas.paste(crop, (x0, y0))
        mask = Image.new("RGB", (out_w, out_h), (0, 0, 0))
        ImageDraw.Draw(mask).rectangle((x0, y0, x1 - 1, y1 - 1), fill=(255, 255, 255))
        control_frames.append(canvas)
        mask_frames.append(mask)
    return control_frames, mask_frames, control_frames[0], {"x0": x0, "y0": y0, "x1": x1, "y1": y1, "w": ds, "h": ds}


def draw_red_box(frames: List[Image.Image], box: dict, line_width: int = 4) -> List[Image.Image]:
    boxed = []
    coords = (box["x0"], box["y0"], box["x1"] - 1, box["y1"] - 1)
    for frame in frames:
        img = frame.copy()
        draw = ImageDraw.Draw(img)
        for i in range(line_width):
            draw.rectangle((coords[0]-i, coords[1]-i, coords[2]+i, coords[3]+i), outline=(255, 0, 0))
        boxed.append(img)
    return boxed


def load_prompt(txt_path: Path) -> str:
    text = txt_path.read_text(encoding="utf-8").strip()
    return text if text else "A coherent natural video continuation around the visible center patch."


def save_preview_assets(sample_dir: Path, control_frames, mask_frames, reference_image, box):
    sample_dir.mkdir(parents=True, exist_ok=True)
    save_video(control_frames, str(sample_dir / "control_center227.mp4"), fps=15, quality=5)
    save_video(mask_frames, str(sample_dir / "mask_center227.mp4"), fps=15, quality=5)
    reference_image.save(sample_dir / "reference_center227_firstframe.png")
    (sample_dir / "box.json").write_text(json.dumps(box, indent=2), encoding="utf-8")


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--input-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--model-id", default="Wan-AI/Wan2.1-VACE-1.3B")
    p.add_argument("--download-source", default="huggingface", choices=["huggingface", "modelscope"])
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--cfg", type=float, default=5.0)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--width", type=int, default=832)
    p.add_argument("--num-frames", type=int, default=81)
    p.add_argument("--use-usp", action="store_true")
    p.add_argument("--samples", nargs="*", default=None, help="Optional list of sample stems or filenames to run.")
    p.add_argument("--predownload-only", action="store_true")
    p.add_argument("--limit", type=int, default=0)
    return p


def main():
    args = build_parser().parse_args()
    if args.predownload_only:
        predownload(args.model_id, args.download_source)
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)
    mp4s = sorted(args.input_dir.glob("*.mp4"))
    if args.samples:
        wanted = set()
        for s in args.samples:
            wanted.add(s)
            if s.endswith(".mp4"):
                wanted.add(Path(s).stem)
            else:
                wanted.add(f"{s}.mp4")
        mp4s = [p for p in mp4s if p.name in wanted or p.stem in wanted]
    if args.limit > 0:
        mp4s = mp4s[:args.limit]
    if not mp4s:
        raise FileNotFoundError(f"No mp4 files found in {args.input_dir}")

    model_configs, tokenizer_config = build_model_configs(args.model_id, args.download_source)
    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device="cuda",
        use_usp=args.use_usp,
        model_configs=model_configs,
        tokenizer_config=tokenizer_config,
        redirect_common_files=False,
    )
    log(f"pipeline ready for {len(mp4s)} samples")

    manifest = []
    for mp4_path in mp4s:
        stem = mp4_path.stem
        txt_path = mp4_path.with_suffix(".txt")
        sample_dir = args.output_dir / stem
        raw_out = sample_dir / "vace_output_raw.mp4"
        boxed_out = sample_dir / "vace_output_boxed.mp4"
        sample_dir.mkdir(parents=True, exist_ok=True)

        if is_rank0():
            prompt = load_prompt(txt_path)
            frames = read_video_frames(mp4_path)
            if len(frames) < args.num_frames:
                raise ValueError(f"{mp4_path.name} has {len(frames)} frames, expected >= {args.num_frames}")
            frames = frames[:args.num_frames]
            control_frames, mask_frames, reference_image, box = preprocess_frames(frames, out_w=args.width, out_h=args.height, ds=227)
            save_preview_assets(sample_dir, control_frames, mask_frames, reference_image, box)
            (sample_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
            payload = {
                "prompt": prompt,
                "box": box,
            }
        else:
            payload = None

        if dist.is_available() and dist.is_initialized():
            obj_list = [payload]
            dist.broadcast_object_list(obj_list, src=0)
            payload = obj_list[0]
            dist.barrier()

        prompt = payload["prompt"]
        box = payload["box"]
        if not is_rank0():
            # Every rank still needs the same inputs.
            frames = read_video_frames(mp4_path)[:args.num_frames]
            control_frames, mask_frames, reference_image, _ = preprocess_frames(frames, out_w=args.width, out_h=args.height, ds=227)

        log(f"running VACE for {stem}")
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

        if is_rank0():
            save_video(video, str(raw_out), fps=15, quality=5)
            boxed = draw_red_box(video, box, line_width=4)
            save_video(boxed, str(boxed_out), fps=15, quality=5)
            manifest.append({
                "sample": stem,
                "prompt_file": str(txt_path),
                "raw_output": str(raw_out),
                "boxed_output": str(boxed_out),
                "box": box,
                "num_frames": args.num_frames,
                "steps": args.steps,
                "cfg": args.cfg,
                "model_id": args.model_id,
            })
            (sample_dir / "result.json").write_text(json.dumps(manifest[-1], indent=2), encoding="utf-8")
            log(f"saved {boxed_out}")

        if dist.is_available() and dist.is_initialized():
            dist.barrier()

    if is_rank0():
        (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        log(f"done: {args.output_dir}")
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
