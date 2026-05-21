import argparse
import json
import os
from pathlib import Path

import torch
from diffsynth.pipelines.wan_video import WanVideoPipeline, ModelConfig
from diffsynth.utils.data import save_video


DEFAULT_NEGATIVE_PROMPT = (
    "색조가 너무 강함, 과도한 노출, 흐릿한 디테일, 자막, 텍스트, 그림, 정적인 장면, "
    "최저 품질, 저품질, jpeg artifacts, ugly, deformed, disfigured, bad hands, bad face, "
    "extra fingers, fused fingers, broken anatomy, cluttered background, many people in background"
)


def parse_tuple(text: str):
    parts = [int(item.strip()) for item in text.split(",") if item.strip()]
    if len(parts) != 2:
        raise ValueError(f"Expected two comma-separated integers, got {text!r}")
    return tuple(parts)


def list_caption_paths(caption_dir: str):
    return sorted(Path(caption_dir).rglob("*.txt"))


def select_caption_paths(all_paths, start_index: int, num_examples: int):
    selected = all_paths[start_index:start_index + num_examples]
    if len(selected) < num_examples:
        raise ValueError(
            f"Requested num_examples={num_examples} starting at start_index={start_index}, "
            f"but only found {len(selected)} caption files."
        )
    return selected


def shard_paths(paths, gpu_index: int, world_size: int):
    return [(global_index, path) for global_index, path in enumerate(paths) if global_index % world_size == gpu_index]


def write_manifest(output_dir: str, selected_paths):
    manifest_path = os.path.join(output_dir, "selected_prompts.json")
    data = []
    for global_index, path in enumerate(selected_paths):
        text = Path(path).read_text(encoding="utf-8").strip()
        data.append(
            {
                "global_index": global_index,
                "caption_path": str(path),
                "caption_file": Path(path).name,
                "prompt": text,
            }
        )
    os.makedirs(output_dir, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def build_pipe(model_root: str, tokenizer_path: str, lora_path: str, lora_alpha: float):
    model_configs = [
        ModelConfig(path=os.path.join(model_root, "diffusion_pytorch_model.safetensors")),
        ModelConfig(path=os.path.join(model_root, "models_t5_umt5-xxl-enc-bf16.pth")),
        ModelConfig(path=os.path.join(model_root, "Wan2.1_VAE.pth")),
    ]
    tokenizer_config = ModelConfig(path=tokenizer_path)
    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device="cuda",
        model_configs=model_configs,
        tokenizer_config=tokenizer_config,
    )
    pipe.load_lora(pipe.dit, lora_path, alpha=lora_alpha)
    return pipe


def main():
    parser = argparse.ArgumentParser(description="Stereo Wan2.1 LoRA batch inference helper.")
    parser.add_argument("--caption_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--model_root", type=str, required=True)
    parser.add_argument("--tokenizer_path", type=str, required=True)
    parser.add_argument("--lora_path", type=str, required=True)
    parser.add_argument("--num_examples", type=int, default=5)
    parser.add_argument("--start_index", type=int, default=0)
    parser.add_argument("--gpu_index", type=int, default=0)
    parser.add_argument("--world_size", type=int, default=1)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--num_frames", type=int, default=81)
    parser.add_argument("--fps", type=int, default=16)
    parser.add_argument("--num_inference_steps", type=int, default=50)
    parser.add_argument("--cfg_scale", type=float, default=5.0)
    parser.add_argument("--sigma_shift", type=float, default=5.0)
    parser.add_argument("--seed_base", type=int, default=1)
    parser.add_argument("--lora_alpha", type=float, default=1.0)
    parser.add_argument("--negative_prompt", type=str, default=DEFAULT_NEGATIVE_PROMPT)
    parser.add_argument("--tile_size", type=str, default="30,52")
    parser.add_argument("--tile_stride", type=str, default="15,26")
    parser.add_argument("--print_selection_only", action="store_true")
    args = parser.parse_args()

    all_paths = list_caption_paths(args.caption_dir)
    selected_paths = select_caption_paths(all_paths, args.start_index, args.num_examples)
    os.makedirs(args.output_dir, exist_ok=True)
    if args.print_selection_only or args.gpu_index == 0:
        write_manifest(args.output_dir, [str(path) for path in selected_paths])

    if args.print_selection_only:
        for global_index, path in enumerate(selected_paths):
            prompt = Path(path).read_text(encoding="utf-8").strip().replace("\n", " ")
            print(f"[selection] global_index={global_index} path={path}")
            print(prompt[:240])
            print("---")
        return

    assigned = shard_paths(selected_paths, gpu_index=args.gpu_index, world_size=args.world_size)
    print(
        f"[stereo-infer] gpu_index={args.gpu_index} world_size={args.world_size} "
        f"assigned={len(assigned)} / {len(selected_paths)}"
    )
    for global_index, path in assigned:
        print(f"[stereo-infer] gpu_index={args.gpu_index} -> {path.name} (global_index={global_index})")

    if len(assigned) == 0:
        return

    pipe = build_pipe(
        model_root=args.model_root,
        tokenizer_path=args.tokenizer_path,
        lora_path=args.lora_path,
        lora_alpha=args.lora_alpha,
    )

    tile_size = parse_tuple(args.tile_size)
    tile_stride = parse_tuple(args.tile_stride)

    for global_index, path in assigned:
        prompt = Path(path).read_text(encoding="utf-8").strip()
        stem = path.stem
        sample_prefix = f"{global_index:03d}_{stem}"
        sample_dir = os.path.join(args.output_dir, sample_prefix)
        os.makedirs(sample_dir, exist_ok=True)

        metadata = {
            "global_index": global_index,
            "caption_path": str(path),
            "prompt": prompt,
            "seed": args.seed_base + global_index,
            "height": args.height,
            "width": args.width,
            "num_frames": args.num_frames,
            "fps": args.fps,
            "num_inference_steps": args.num_inference_steps,
            "cfg_scale": args.cfg_scale,
            "sigma_shift": args.sigma_shift,
            "lora_path": args.lora_path,
            "gpu_index": args.gpu_index,
        }
        with open(os.path.join(sample_dir, "metadata.json"), "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)
        with open(os.path.join(sample_dir, "prompt.txt"), "w", encoding="utf-8") as f:
            f.write(prompt + "\n")

        video = pipe(
            prompt=prompt,
            negative_prompt=args.negative_prompt,
            seed=args.seed_base + global_index,
            height=args.height,
            width=args.width,
            num_frames=args.num_frames,
            cfg_scale=args.cfg_scale,
            num_inference_steps=args.num_inference_steps,
            sigma_shift=args.sigma_shift,
            tiled=True,
            tile_size=tile_size,
            tile_stride=tile_stride,
        )
        save_path = os.path.join(sample_dir, f"{sample_prefix}.mp4")
        save_video(video, save_path, fps=args.fps, quality=5)
        print(f"[stereo-infer] saved {save_path}")
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
