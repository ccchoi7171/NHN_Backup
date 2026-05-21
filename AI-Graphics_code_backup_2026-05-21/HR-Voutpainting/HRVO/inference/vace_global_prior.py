from __future__ import annotations

import gc
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from HRVO.common import VACE_HW, ensure_diffsynth_on_path, write_json, write_video_tensor

ensure_diffsynth_on_path()
from diffsynth import ModelConfig  # type: ignore  # noqa: E402
from diffsynth.pipelines.wan_video import WanVideoPipeline  # type: ignore  # noqa: E402

NEGATIVE_PROMPT = (
    "oversaturated colors, overexposed, static, blurry details, subtitles, style, artwork, painting, still image, "
    "overall gray tone, worst quality, low quality, JPEG compression artifacts, ugly, malformed, extra fingers"
)


def _video_to_pil_list(video: torch.Tensor) -> list[Image.Image]:
    video_uint8 = video.add(1.0).mul(127.5).clamp(0, 255).to(torch.uint8).cpu()
    return [Image.fromarray(frame.permute(1, 2, 0).numpy()).convert("RGB") for frame in video_uint8.permute(1, 0, 2, 3)]


def _pil_list_to_video(frames: list[Image.Image]) -> torch.Tensor:
    import numpy as np
    tensors = [torch.from_numpy(np.array(frame, copy=True)).permute(2, 0, 1) for frame in frames]
    video = torch.stack(tensors, dim=1).float().div(127.5).sub(1.0)
    return video


def paste_box_coords(canvas_w: int = 832, canvas_h: int = 480, box_w: int = 227, box_h: int = 227) -> tuple[int, int, int, int]:
    x0 = (canvas_w - box_w) // 2
    y0 = (canvas_h - box_h) // 2
    return x0, y0, x0 + box_w, y0 + box_h


def build_vace_control_frames(source_video: torch.Tensor, box_size: int = 227) -> tuple[list[Image.Image], list[Image.Image], Image.Image, dict]:
    frames = _video_to_pil_list(source_video)
    x0, y0, x1, y1 = paste_box_coords(VACE_HW[1], VACE_HW[0], box_size, box_size)
    controls, masks = [], []
    for frame in frames:
        crop = frame.resize((box_size, box_size), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (VACE_HW[1], VACE_HW[0]), (0, 0, 0))
        canvas.paste(crop, (x0, y0))
        mask = Image.new("RGB", (VACE_HW[1], VACE_HW[0]), (0, 0, 0))
        ImageDraw.Draw(mask).rectangle((x0, y0, x1 - 1, y1 - 1), fill=(255, 255, 255))
        controls.append(canvas)
        masks.append(mask)
    return controls, masks, controls[0], {"x0": x0, "y0": y0, "x1": x1, "y1": y1, "w": box_size, "h": box_size}


def load_vace_pipe(pretrained_vace_path: str, tokenizer_root: str, device: str, torch_dtype: torch.dtype) -> WanVideoPipeline:
    model_configs = [
        ModelConfig(path=str(Path(pretrained_vace_path) / "diffusion_pytorch_model.safetensors")),
        ModelConfig(path=str(Path(pretrained_vace_path) / "models_t5_umt5-xxl-enc-bf16.pth")),
        ModelConfig(path=str(Path(pretrained_vace_path) / "Wan2.1_VAE.pth")),
    ]
    tokenizer_config = ModelConfig(path=str(Path(tokenizer_root)))
    return WanVideoPipeline.from_pretrained(
        torch_dtype=torch_dtype,
        device=device,
        model_configs=model_configs,
        tokenizer_config=tokenizer_config,
        redirect_common_files=False,
    )


def run_vace_global_prior(
    source_video: torch.Tensor,
    prompt: str,
    pretrained_vace_path: str,
    tokenizer_root: str,
    output_dir: str,
    seed: int = 1,
    num_inference_steps: int = 30,
    cfg_scale: float = 5.0,
    device: str = "cuda",
    torch_dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, dict]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    controls, masks, reference_image, box = build_vace_control_frames(source_video)
    pipe = load_vace_pipe(pretrained_vace_path=pretrained_vace_path, tokenizer_root=tokenizer_root, device=device, torch_dtype=torch_dtype)
    video = pipe(
        prompt=prompt,
        negative_prompt=NEGATIVE_PROMPT,
        vace_video=controls,
        vace_video_mask=masks,
        vace_reference_image=reference_image,
        vace_scale=1.0,
        seed=seed,
        cfg_scale=cfg_scale,
        num_inference_steps=num_inference_steps,
        num_frames=source_video.shape[1],
        height=VACE_HW[0],
        width=VACE_HW[1],
        tiled=True,
    )
    video_tensor = _pil_list_to_video(video)
    write_video_tensor(video_tensor, output_dir / "vace_output_raw.mp4")
    write_json({"prompt": prompt, "box": box, "steps": num_inference_steps, "cfg_scale": cfg_scale}, output_dir / "vace_meta.json")
    del pipe
    del video
    del controls
    del masks
    del reference_image
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return video_tensor, {"box": box, "output_dir": str(output_dir)}
