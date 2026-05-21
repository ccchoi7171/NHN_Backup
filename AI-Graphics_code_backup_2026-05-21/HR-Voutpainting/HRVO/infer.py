from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import torch

from HRVO.common import center_crop_square_video, ensure_diffsynth_on_path, read_caption_from_txt, read_video_tensor, set_seed, write_json, write_video_tensor
from HRVO.inference.lf_projection import InferenceLFProjector
from HRVO.inference.tiled_infer import run_tiled_generation
from HRVO.inference.vace_global_prior import run_vace_global_prior
from HRVO.models.wan_outpaint_model import HRVOCAAConfig, HRVOWanOutpaintModel

ensure_diffsynth_on_path()
from diffsynth import ModelConfig  # type: ignore  # noqa: E402
from diffsynth.pipelines.wan_video import WanVideoPipeline  # type: ignore  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="HRVO standalone inference")
    p.add_argument("--input_video", required=True)
    p.add_argument("--prompt", default="")
    p.add_argument("--vace_model_path", required=True)
    p.add_argument("--wan_model_path", required=True)
    p.add_argument("--caa_checkpoint", default="")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--final_width", type=int, default=1920)
    p.add_argument("--final_height", type=int, default=1080)
    p.add_argument("--tile_size", type=int, default=512)
    p.add_argument("--tile_overlap", type=int, default=128)
    p.add_argument("--temporal_chunk_size", type=int, default=17)
    p.add_argument("--lf_mode", default="gaussian_sigma40")
    p.add_argument("--num_rounds", type=int, default=1)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--guidance_scale", type=float, default=5.0)
    p.add_argument("--text_strength", type=float, default=0.2)
    p.add_argument("--num_frames", type=int, default=81)
    p.add_argument("--num_inference_steps", type=int, default=30)
    p.add_argument("--torch_dtype", default="bfloat16", choices=["float32", "bfloat16"])
    return p


def resolve_tokenizer_root(pretrained_wan_path: str) -> str:
    candidate = Path(pretrained_wan_path) / "google" / "umt5-xxl"
    if candidate.exists():
        return str(candidate)
    repo_root = Path(__file__).resolve().parent.parent
    fallback = repo_root / "models" / "Wan-AI" / "Wan2.1-T2V-1.3B" / "google" / "umt5-xxl"
    if fallback.exists():
        return str(fallback)
    raise FileNotFoundError(f"Tokenizer root not found under {candidate} or {fallback}")


def load_wan_pipe(pretrained_wan_path: str, device: str, dtype: torch.dtype) -> WanVideoPipeline:
    tokenizer_root = resolve_tokenizer_root(pretrained_wan_path)
    model_configs = [
        ModelConfig(path=str(Path(pretrained_wan_path) / "diffusion_pytorch_model.safetensors")),
        ModelConfig(path=str(Path(pretrained_wan_path) / "models_t5_umt5-xxl-enc-bf16.pth")),
        ModelConfig(path=str(Path(pretrained_wan_path) / "Wan2.1_VAE.pth")),
    ]
    tokenizer_config = ModelConfig(path=tokenizer_root)
    return WanVideoPipeline.from_pretrained(
        torch_dtype=dtype,
        device=device,
        model_configs=model_configs,
        tokenizer_config=tokenizer_config,
        redirect_common_files=False,
    )


def load_model_config_from_checkpoint(checkpoint_path: str) -> HRVOCAAConfig | None:
    if not checkpoint_path:
        return None
    payload = torch.load(checkpoint_path, map_location="cpu")
    model_config = payload.get("model_config")
    if model_config is None:
        return None
    return HRVOCAAConfig(**model_config)


def main() -> None:
    args = build_parser().parse_args()
    set_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if args.torch_dtype == "bfloat16" and device.startswith("cuda") else torch.float32

    source_video = read_video_tensor(args.input_video, num_frames=args.num_frames)
    source_video = center_crop_square_video(source_video, size=512)
    prompt = args.prompt.strip() or read_caption_from_txt(args.input_video)
    write_video_tensor(source_video, output_dir / "input_source_512.mp4")

    model_config = load_model_config_from_checkpoint(args.caa_checkpoint) or HRVOCAAConfig()
    tokenizer_root = resolve_tokenizer_root(args.wan_model_path)
    vace_video, vace_meta = run_vace_global_prior(
        source_video=source_video,
        prompt=prompt,
        pretrained_vace_path=args.vace_model_path,
        tokenizer_root=tokenizer_root,
        output_dir=str(output_dir / "stage1_vace"),
        seed=args.seed,
        num_inference_steps=args.num_inference_steps,
        cfg_scale=args.guidance_scale,
        device=device,
        torch_dtype=dtype,
    )
    lf_canvas = InferenceLFProjector().project(vace_video, lf_mode=args.lf_mode)
    write_video_tensor(lf_canvas, output_dir / "stage1_lf_canvas_1920x1088.mp4")

    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    pipe = load_wan_pipe(args.wan_model_path, device=device, dtype=dtype)
    model = HRVOWanOutpaintModel(base_model=pipe.dit, config=model_config).to(device=device, dtype=dtype)
    if args.caa_checkpoint:
        payload = torch.load(args.caa_checkpoint, map_location="cpu")
        missing, unexpected = model.load_trainable_state_dict(payload["model_state"])
        write_json({"missing": missing, "unexpected": unexpected}, output_dir / "checkpoint_load_report.json")
    model.eval()

    tile_guidance_scale = args.guidance_scale * args.text_strength
    result = run_tiled_generation(
        model=model,
        pipe=pipe,
        source_video=source_video,
        lf_canvas=lf_canvas,
        prompt=prompt,
        output_dir=str(output_dir / "stage2_tiled"),
        tile_size=args.tile_size,
        num_inference_steps=args.num_inference_steps,
        guidance_scale=tile_guidance_scale,
        tile_overlap=args.tile_overlap,
        temporal_chunk_size=args.temporal_chunk_size,
        num_rounds=args.num_rounds,
        final_width=args.final_width,
        final_height=args.final_height,
        seed=args.seed,
        device=device,
        dtype=dtype,
    )
    manifest = {
        "input_video": args.input_video,
        "prompt": prompt,
        "vace_model_path": args.vace_model_path,
        "wan_model_path": args.wan_model_path,
        "caa_checkpoint": args.caa_checkpoint,
        "lf_mode": args.lf_mode,
        "num_inference_steps": args.num_inference_steps,
        "tile_overlap": args.tile_overlap,
        "temporal_chunk_size": args.temporal_chunk_size,
        "num_rounds": args.num_rounds,
        "text_strength": args.text_strength,
        "guidance_scale": args.guidance_scale,
        "tile_guidance_scale": tile_guidance_scale,
        "model_config": asdict(model_config),
        "stage1_vace": vace_meta,
        "stage2_output_dir": result["output_dir"],
    }
    write_json(manifest, output_dir / "infer_manifest.json")


if __name__ == "__main__":
    main()
