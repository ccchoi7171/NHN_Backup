#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import gc
import json
import numpy as np
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence


SCRIPT_DIR = Path(__file__).resolve().parent
BACKEND_ROOT = Path("/data/AI-Graphics/Applications/DiffSynth-Studio")
MODEL_ROOT = Path("/data/AI-Graphics/Stereoscopic/repos/UCPE/models/Wan-AI/Wan2.1-T2V-1.3B")
TOKENIZER_PATH = MODEL_ROOT / "google" / "umt5-xxl"
PROMPT_CSV = SCRIPT_DIR / "_prompt" / "prompt.csv"
LORA_ROOT = SCRIPT_DIR / "_lora_model"

os.environ.setdefault("DIFFSYNTH_SKIP_DOWNLOAD", "true")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

import imageio.v2 as imageio
import torch
from tqdm import tqdm

from diffsynth.pipelines.wan_video import ModelConfig, WanVideoPipeline


DEFAULT_NEGATIVE_PROMPT = (
    "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, "
    "images, static, overall gray, worst quality, low quality, JPEG compression residue, ugly, "
    "incomplete, extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, "
    "misshapen limbs, fused fingers, still picture, messy background, three legs, many people "
    "in the background, walking backwards"
)


@dataclass(frozen=True)
class PromptRow:
    index: int
    file_name: str
    prompt: str


@dataclass(frozen=True)
class LoraSpec:
    name: str
    lora_path: Path
    output_dir: Path
    suffix: str


@dataclass
class RuntimeState:
    generated: int = 0
    skipped: int = 0
    failed: int = 0
    true_batch_enabled: bool = True


@dataclass(frozen=True)
class ResumeInfo:
    existing_output_names: frozenset[str]
    completed_prefix_count: int


def parse_pair(value: str) -> tuple[int, int]:
    parts = [part.strip() for part in value.split(",") if part.strip()]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(f"Expected two comma-separated integers, got {value!r}")
    try:
        return int(parts[0]), int(parts[1])
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected two integers, got {value!r}") from exc


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run chunked Wan2.1 T2V inference for 3 LoRAs over prompt.csv on a single GPU. "
            "Default order is chunk-major then LoRA-major: filtered -> raw -> abla for each chunk."
        )
    )
    parser.add_argument("--prompt-csv", type=Path, default=PROMPT_CSV)
    parser.add_argument("--model-root", type=Path, default=MODEL_ROOT)
    parser.add_argument("--tokenizer-path", type=Path, default=TOKENIZER_PATH)
    parser.add_argument("--output-root", type=Path, default=SCRIPT_DIR)
    parser.add_argument("--chunk-size", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--num-frames", type=int, default=81)
    parser.add_argument("--fps", type=int, default=16)
    parser.add_argument("--num-inference-steps", type=int, default=30)
    parser.add_argument("--cfg-scale", type=float, default=5.0)
    parser.add_argument("--sigma-shift", type=float, default=5.0)
    parser.add_argument("--seed-base", type=int, default=33333333)
    parser.add_argument("--lora-alpha", type=float, default=1.0)
    parser.add_argument("--tile-size", type=parse_pair, default=(30, 52))
    parser.add_argument("--tile-stride", type=parse_pair, default=(15, 26))
    parser.add_argument(
        "--true-batch-mode",
        choices=("auto", "never"),
        default="never",
        help=(
            "auto: try real prompt batching for size>1 and fall back to sequential if Wan runtime rejects it; "
            "never: always run prompts sequentially inside each micro-batch."
        ),
    )
    parser.add_argument("--quality", type=int, default=5)
    parser.add_argument("--cuda-device", type=int, default=0)
    return parser


def default_lora_specs(output_root: Path) -> list[LoraSpec]:
    return [
        LoraSpec(
            name="filtered",
            lora_path=LORA_ROOT / "filtered-step-1400.safetensors",
            output_dir=output_root / "filtered",
            suffix="filtered",
        ),
        LoraSpec(
            name="raw",
            lora_path=LORA_ROOT / "raw-step-1400.safetensors",
            output_dir=output_root / "raw",
            suffix="raw",
        ),
        LoraSpec(
            name="abla",
            lora_path=LORA_ROOT / "vr180-step-1400.safetensors",
            output_dir=output_root / "abla",
            suffix="abla",
        ),
    ]


def no_progress(iterable: Iterable):
    return iterable


def sanitize_name(value: str) -> str:
    cleaned = value.strip().replace("/", "_").replace("\\", "_")
    if not cleaned:
        raise ValueError("Encountered empty file_name after sanitization.")
    return cleaned


def output_path_for(row: PromptRow, spec: LoraSpec) -> Path:
    return spec.output_dir / f"{sanitize_name(row.file_name)}_{spec.suffix}.mp4"


def output_exists(path: Path) -> bool:
    return path.exists() and path.stat().st_size > 0


def build_resume_info(rows: Sequence[PromptRow], spec: LoraSpec) -> ResumeInfo:
    existing_output_names = frozenset(
        path.name
        for path in spec.output_dir.glob("*.mp4")
        if output_exists(path)
    )
    completed_prefix_count = 0
    for row in rows:
        if output_path_for(row, spec).name not in existing_output_names:
            break
        completed_prefix_count += 1
    return ResumeInfo(
        existing_output_names=existing_output_names,
        completed_prefix_count=completed_prefix_count,
    )


def ensure_paths(args: argparse.Namespace, lora_specs: Sequence[LoraSpec]) -> None:
    required_dirs = [BACKEND_ROOT, args.model_root, args.tokenizer_path]
    required_files = [
        args.prompt_csv,
        args.model_root / "diffusion_pytorch_model.safetensors",
        args.model_root / "models_t5_umt5-xxl-enc-bf16.pth",
        args.model_root / "Wan2.1_VAE.pth",
        *(spec.lora_path for spec in lora_specs),
    ]
    for directory in required_dirs:
        if not directory.is_dir():
            raise FileNotFoundError(f"Required directory is missing: {directory}")
    for path in required_files:
        if not path.is_file():
            raise FileNotFoundError(f"Required file is missing: {path}")
    for spec in lora_specs:
        spec.output_dir.mkdir(parents=True, exist_ok=True)


def load_prompts(csv_path: Path, start_index: int, limit: int | None) -> list[PromptRow]:
    rows: list[PromptRow] = []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        expected = {"file_name", "prompt"}
        if reader.fieldnames is None or not expected.issubset(set(reader.fieldnames)):
            raise ValueError(f"{csv_path} must contain headers {sorted(expected)}, found {reader.fieldnames}")
        for index, raw in enumerate(reader):
            file_name = (raw.get("file_name") or "").strip()
            prompt = (raw.get("prompt") or "").strip()
            if not file_name:
                raise ValueError(f"Row {index} has an empty file_name.")
            if not prompt:
                raise ValueError(f"Row {index} has an empty prompt.")
            rows.append(PromptRow(index=index, file_name=file_name, prompt=prompt))
    selected = rows[start_index:]
    if limit is not None:
        selected = selected[:limit]
    if not selected:
        raise ValueError("No prompt rows selected. Check --start-index / --limit.")
    return selected


def batched(items: Sequence[PromptRow], size: int) -> Iterable[list[PromptRow]]:
    for start in range(0, len(items), size):
        yield list(items[start:start + size])


def build_pipe(model_root: Path, tokenizer_path: Path) -> WanVideoPipeline:
    model_configs = [
        ModelConfig(path=str(model_root / "diffusion_pytorch_model.safetensors")),
        ModelConfig(path=str(model_root / "models_t5_umt5-xxl-enc-bf16.pth")),
        ModelConfig(path=str(model_root / "Wan2.1_VAE.pth")),
    ]
    tokenizer_config = ModelConfig(path=str(tokenizer_path))
    return WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device="cuda",
        model_configs=model_configs,
        tokenizer_config=tokenizer_config,
    )


class PipelineManager:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.pipe: WanVideoPipeline | None = None
        self.current_lora_name: str | None = None
        self.hotload_supported: bool | None = None

    def _dispose_pipe(self) -> None:
        if self.pipe is not None:
            del self.pipe
            self.pipe = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        self.current_lora_name = None

    def invalidate(self) -> None:
        self._dispose_pipe()

    def close(self) -> None:
        self._dispose_pipe()

    def _build_pipe(self) -> WanVideoPipeline:
        pipe = build_pipe(self.args.model_root, self.args.tokenizer_path)
        return pipe

    def _load_lora(self, pipe: WanVideoPipeline, lora_path: Path, *, hotload: bool) -> None:
        for attr_name in ("dit", "dit2"):
            module = getattr(pipe, attr_name, None)
            if module is not None:
                pipe.load_lora(module, str(lora_path), alpha=self.args.lora_alpha, hotload=hotload, verbose=0)

    def acquire(self, spec: LoraSpec) -> WanVideoPipeline:
        if self.pipe is None:
            self.pipe = self._build_pipe()
            if self.hotload_supported is None and not getattr(self.pipe, "vram_management_enabled", False):
                self.hotload_supported = False
                tqdm.write(
                    "[infer1000x3] VRAM management is disabled for the loaded Wan pipeline. "
                    "Using rebuild-per-LoRA mode."
                )
        if self.current_lora_name == spec.name:
            return self.pipe

        if self.hotload_supported is not False:
            try:
                self.pipe.clear_lora(verbose=0)
                self._load_lora(self.pipe, spec.lora_path, hotload=True)
                self.hotload_supported = True
                self.current_lora_name = spec.name
                return self.pipe
            except Exception as exc:
                tqdm.write(
                    f"[infer1000x3] LoRA hotload is unavailable ({type(exc).__name__}: {exc}). "
                    "Falling back to rebuild-per-LoRA mode."
                )
                self.hotload_supported = False
                self._dispose_pipe()

        if self.pipe is None:
            self.pipe = self._build_pipe()
        elif self.current_lora_name is not None:
            self._dispose_pipe()
            self.pipe = self._build_pipe()
        self._load_lora(self.pipe, spec.lora_path, hotload=False)
        self.current_lora_name = spec.name
        return self.pipe


def split_floatpoint_batch(pipe: WanVideoPipeline, decoded: torch.Tensor) -> list[list]:
    if decoded.ndim != 5:
        raise ValueError(f"Expected decoded tensor with shape [B, C, T, H, W], got {tuple(decoded.shape)}")
    videos = []
    for batch_index in range(decoded.shape[0]):
        videos.append(pipe.vae_output_to_video(decoded[batch_index:batch_index + 1]))
    return videos


def infer_true_batch(pipe: WanVideoPipeline, rows: Sequence[PromptRow], args: argparse.Namespace) -> list[list]:
    prompts = [row.prompt for row in rows]
    negative_prompts = [DEFAULT_NEGATIVE_PROMPT] * len(rows)
    decoded = pipe(
        prompt=prompts if len(prompts) > 1 else prompts[0],
        negative_prompt=negative_prompts if len(negative_prompts) > 1 else negative_prompts[0],
        seed=args.seed_base + rows[0].index,
        height=args.height,
        width=args.width,
        num_frames=args.num_frames,
        cfg_scale=args.cfg_scale,
        num_inference_steps=args.num_inference_steps,
        sigma_shift=args.sigma_shift,
        tiled=True,
        tile_size=args.tile_size,
        tile_stride=args.tile_stride,
        progress_bar_cmd=no_progress,
        output_type="floatpoint",
    )
    if not isinstance(decoded, torch.Tensor):
        raise TypeError(f"Expected floatpoint output tensor from Wan pipeline, got {type(decoded)!r}")
    videos = split_floatpoint_batch(pipe, decoded)
    if len(videos) != len(rows):
        raise ValueError(f"Expected {len(rows)} videos from batch decode, got {len(videos)}")
    return videos


def infer_sequential(pipe: WanVideoPipeline, rows: Sequence[PromptRow], args: argparse.Namespace) -> list[list]:
    videos = []
    for row in rows:
        decoded = pipe(
            prompt=row.prompt,
            negative_prompt=DEFAULT_NEGATIVE_PROMPT,
            seed=args.seed_base + row.index,
            height=args.height,
            width=args.width,
            num_frames=args.num_frames,
            cfg_scale=args.cfg_scale,
            num_inference_steps=args.num_inference_steps,
            sigma_shift=args.sigma_shift,
            tiled=True,
            tile_size=args.tile_size,
            tile_stride=args.tile_stride,
            progress_bar_cmd=no_progress,
            output_type="floatpoint",
        )
        if not isinstance(decoded, torch.Tensor):
            raise TypeError(f"Expected floatpoint output tensor from Wan pipeline, got {type(decoded)!r}")
        split = split_floatpoint_batch(pipe, decoded)
        if len(split) != 1:
            raise ValueError(f"Expected one decoded video for prompt index {row.index}, got {len(split)}")
        videos.append(split[0])
    return videos


def infer_rows(
    manager: PipelineManager,
    spec: LoraSpec,
    rows: Sequence[PromptRow],
    args: argparse.Namespace,
    runtime: RuntimeState,
) -> list[list]:
    pipe = manager.acquire(spec)
    if len(rows) == 1 or args.batch_size <= 1 or args.true_batch_mode == "never" or not runtime.true_batch_enabled:
        return infer_sequential(pipe, rows, args)
    try:
        return infer_true_batch(pipe, rows, args)
    except Exception as exc:
        runtime.true_batch_enabled = False
        tqdm.write(
            f"[infer1000x3] True batch fallback engaged after {type(exc).__name__}: {exc}. "
            "Remaining work will use sequential inference inside each 2-sample micro-batch."
        )
        manager.invalidate()
        pipe = manager.acquire(spec)
        return infer_sequential(pipe, rows, args)


def write_video(frames: Sequence, save_path: Path, fps: int, quality: int) -> None:
    save_path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(str(save_path), fps=fps, quality=quality)
    try:
        for frame in frames:
            writer.append_data(np.asarray(frame))
    finally:
        writer.close()


def config_payload(args: argparse.Namespace, lora_specs: Sequence[LoraSpec], selected_rows: Sequence[PromptRow]) -> dict:
    return {
        "prompt_csv": str(args.prompt_csv),
        "model_root": str(args.model_root),
        "tokenizer_path": str(args.tokenizer_path),
        "output_root": str(args.output_root),
        "chunk_size": args.chunk_size,
        "batch_size": args.batch_size,
        "start_index": args.start_index,
        "limit": args.limit,
        "overwrite": args.overwrite,
        "dry_run": args.dry_run,
        "true_batch_mode": args.true_batch_mode,
        "height": args.height,
        "width": args.width,
        "num_frames": args.num_frames,
        "fps": args.fps,
        "num_inference_steps": args.num_inference_steps,
        "cfg_scale": args.cfg_scale,
        "sigma_shift": args.sigma_shift,
        "seed_base": args.seed_base,
        "lora_alpha": args.lora_alpha,
        "tile_size": list(args.tile_size),
        "tile_stride": list(args.tile_stride),
        "cuda_device": args.cuda_device,
        "selected_prompt_count": len(selected_rows),
        "prompt_index_span": [selected_rows[0].index, selected_rows[-1].index],
        "lora_specs": [
            {
                "name": spec.name,
                "lora_path": str(spec.lora_path),
                "output_dir": str(spec.output_dir),
                "suffix": spec.suffix,
            }
            for spec in lora_specs
        ],
    }


def write_run_config(args: argparse.Namespace, lora_specs: Sequence[LoraSpec], selected_rows: Sequence[PromptRow]) -> Path:
    config_path = args.output_root / "infer1000x3_run_config.json"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(
        json.dumps(config_payload(args, lora_specs, selected_rows), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return config_path


def print_plan(args: argparse.Namespace, rows: Sequence[PromptRow], lora_specs: Sequence[LoraSpec]) -> None:
    chunk_ranges = []
    for start in range(0, len(rows), args.chunk_size):
        chunk = rows[start:start + args.chunk_size]
        chunk_ranges.append((chunk[0].index, chunk[-1].index, len(chunk)))
    print("[infer1000x3] selected_prompts=", len(rows))
    print("[infer1000x3] chunk_size=", args.chunk_size)
    print("[infer1000x3] batch_size=", args.batch_size)
    print("[infer1000x3] true_batch_mode=", args.true_batch_mode)
    print("[infer1000x3] chunk_ranges=", chunk_ranges[:5], "..." if len(chunk_ranges) > 5 else "")
    print("[infer1000x3] lora_order=", [spec.name for spec in lora_specs])


def print_resume_plan(rows: Sequence[PromptRow], lora_specs: Sequence[LoraSpec], resume_infos: dict[str, ResumeInfo]) -> None:
    for spec in lora_specs:
        resume_info = resume_infos[spec.name]
        next_index = None
        if resume_info.completed_prefix_count < len(rows):
            next_index = rows[resume_info.completed_prefix_count].index
        print(
            "[infer1000x3] resume",
            {
                "lora": spec.name,
                "completed_prefix_count": resume_info.completed_prefix_count,
                "existing_outputs": len(resume_info.existing_output_names),
                "next_prompt_index": next_index,
            },
        )


def run(args: argparse.Namespace) -> int:
    args.output_root = args.output_root.resolve()
    lora_specs = default_lora_specs(args.output_root)
    ensure_paths(args, lora_specs)
    if args.chunk_size <= 0:
        raise ValueError("--chunk-size must be >= 1")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be >= 1")

    rows = load_prompts(args.prompt_csv, start_index=args.start_index, limit=args.limit)
    config_path = write_run_config(args, lora_specs, rows)

    print("[infer1000x3] backend_root=", BACKEND_ROOT)
    print("[infer1000x3] model_root=", args.model_root)
    print("[infer1000x3] tokenizer_path=", args.tokenizer_path)
    print("[infer1000x3] prompt_csv=", args.prompt_csv)
    print("[infer1000x3] output_root=", args.output_root)
    print("[infer1000x3] saved_run_config=", config_path)
    print_plan(args, rows, lora_specs)

    resume_infos = {spec.name: build_resume_info(rows, spec) for spec in lora_specs}
    print_resume_plan(rows, lora_specs, resume_infos)

    if args.dry_run:
        return 0

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. This script requires a GPU-enabled PyTorch runtime.")
    torch.cuda.set_device(args.cuda_device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    runtime = RuntimeState(true_batch_enabled=args.true_batch_mode == "auto")
    manager = PipelineManager(args)
    total_jobs = len(rows) * len(lora_specs)
    overall = tqdm(total=total_jobs, desc="infer1000x3", unit="video")

    try:
        for chunk_start in range(0, len(rows), args.chunk_size):
            chunk = rows[chunk_start:chunk_start + args.chunk_size]
            chunk_label = f"{chunk[0].index}-{chunk[-1].index}"
            for spec in lora_specs:
                resume_info = resume_infos[spec.name]
                if not args.overwrite and chunk_start + len(chunk) <= resume_info.completed_prefix_count:
                    runtime.skipped += len(chunk)
                    overall.update(len(chunk))
                    overall.set_postfix(
                        generated=runtime.generated,
                        skipped=runtime.skipped,
                        failed=runtime.failed,
                        true_batch=runtime.true_batch_enabled,
                    )
                    tqdm.write(
                        f"[infer1000x3] resume-skip chunk={chunk_label} lora={spec.name} "
                        f"items={len(chunk)}"
                    )
                    continue

                overall.set_description(f"{spec.name}:{chunk_label}")
                tqdm.write(
                    f"[infer1000x3] chunk={chunk_label} lora={spec.name} "
                    f"items={len(chunk)} output_dir={spec.output_dir}"
                )
                for row_batch in batched(chunk, args.batch_size):
                    pending_rows = []
                    pending_paths = []
                    for row in row_batch:
                        selected_offset = chunk_start + (row.index - chunk[0].index)
                        save_path = output_path_for(row, spec)
                        if not args.overwrite and (
                            selected_offset < resume_info.completed_prefix_count
                            or save_path.name in resume_info.existing_output_names
                            or output_exists(save_path)
                        ):
                            runtime.skipped += 1
                            overall.update(1)
                        else:
                            pending_rows.append(row)
                            pending_paths.append(save_path)
                    if not pending_rows:
                        overall.set_postfix(
                            generated=runtime.generated,
                            skipped=runtime.skipped,
                            failed=runtime.failed,
                            true_batch=runtime.true_batch_enabled,
                        )
                        continue

                    try:
                        videos = infer_rows(manager, spec, pending_rows, args, runtime)
                        for save_path, frames in zip(pending_paths, videos, strict=True):
                            write_video(frames, save_path, fps=args.fps, quality=args.quality)
                            runtime.generated += 1
                            overall.update(1)
                            tqdm.write(f"[infer1000x3] saved {save_path}")
                        gc.collect()
                        torch.cuda.empty_cache()
                    except Exception:
                        runtime.failed += len(pending_rows)
                        raise

                    overall.set_postfix(
                        generated=runtime.generated,
                        skipped=runtime.skipped,
                        failed=runtime.failed,
                        true_batch=runtime.true_batch_enabled,
                    )
    finally:
        manager.close()
        overall.close()

    print(
        f"[infer1000x3] done generated={runtime.generated} skipped={runtime.skipped} "
        f"failed={runtime.failed} true_batch_enabled={runtime.true_batch_enabled}"
    )
    return 0


def main() -> None:
    args = build_arg_parser().parse_args()
    raise SystemExit(run(args))


if __name__ == "__main__":
    main()
