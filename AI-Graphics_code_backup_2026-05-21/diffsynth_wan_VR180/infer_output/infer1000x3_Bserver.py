#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import gc
import json
import multiprocessing as mp
import os
import queue
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np


DEFAULT_INFER_OUTPUT_ROOT = Path("/data/AI-Graphics/Stereoscopic/repos/diffsynth_wan_VR180/infer_output")
SCRIPT_DIR = DEFAULT_INFER_OUTPUT_ROOT if DEFAULT_INFER_OUTPUT_ROOT.exists() else Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
AI_GRAPHICS_ROOT = REPO_ROOT.parents[2]
BACKEND_ROOT = Path(
    os.environ.get("DIFFSYNTH_BACKEND_ROOT", str(AI_GRAPHICS_ROOT / "Applications" / "DiffSynth-Studio"))
)
MODEL_ROOT = Path(
    os.environ.get(
        "WAN21_MODEL_ROOT",
        str(AI_GRAPHICS_ROOT / "Stereoscopic" / "repos" / "UCPE" / "models" / "Wan-AI" / "Wan2.1-T2V-1.3B"),
    )
)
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


@dataclass(frozen=True)
class ResumeInfo:
    existing_output_names: frozenset[str]
    completed_prefix_count: int


@dataclass
class RuntimeState:
    generated: int = 0
    skipped: int = 0
    failed: int = 0


def parse_pair(value: str) -> tuple[int, int]:
    parts = [part.strip() for part in value.split(",") if part.strip()]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(f"Expected two comma-separated integers, got {value!r}")
    try:
        return int(parts[0]), int(parts[1])
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected two integers, got {value!r}") from exc


def parse_gpu_ids(value: str) -> tuple[int, ...]:
    try:
        gpu_ids = tuple(int(part.strip()) for part in value.split(",") if part.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected comma-separated GPU ids, got {value!r}") from exc
    if not gpu_ids:
        raise argparse.ArgumentTypeError("At least one GPU id is required.")
    if len(set(gpu_ids)) != len(gpu_ids):
        raise argparse.ArgumentTypeError(f"GPU ids must be unique, got {value!r}")
    return gpu_ids


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run chunked Wan2.1 T2V inference for 3 LoRAs over prompt.csv using 4 independent GPUs. "
            "Each worker GPU generates one sample at a time; chunk-major order is filtered -> raw -> abla."
        )
    )
    parser.add_argument("--backend-root", type=Path, default=BACKEND_ROOT)
    parser.add_argument("--prompt-csv", type=Path, default=PROMPT_CSV)
    parser.add_argument("--lora-root", type=Path, default=LORA_ROOT)
    parser.add_argument("--model-root", type=Path, default=MODEL_ROOT)
    parser.add_argument("--tokenizer-path", type=Path, default=TOKENIZER_PATH)
    parser.add_argument("--output-root", type=Path, default=SCRIPT_DIR)
    parser.add_argument("--worker-log-dir", type=Path, default=None)
    parser.add_argument("--gpu-ids", type=parse_gpu_ids, default=(0, 1, 2, 3))
    parser.add_argument("--chunk-size", type=int, default=50)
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
    parser.add_argument("--quality", type=int, default=5)
    return parser


def default_lora_specs(output_root: Path, lora_root: Path) -> list[LoraSpec]:
    return [
        LoraSpec(
            name="filtered",
            lora_path=lora_root / "filtered-step-1400.safetensors",
            output_dir=output_root / "filtered",
            suffix="filtered",
        ),
        LoraSpec(
            name="raw",
            lora_path=lora_root / "raw-step-1400.safetensors",
            output_dir=output_root / "raw",
            suffix="raw",
        ),
        LoraSpec(
            name="abla",
            lora_path=lora_root / "vr180-step-1400.safetensors",
            output_dir=output_root / "abla",
            suffix="abla",
        ),
    ]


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
    required_dirs = [args.backend_root, args.model_root, args.tokenizer_path]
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
    args.output_root.mkdir(parents=True, exist_ok=True)
    args.worker_log_dir.mkdir(parents=True, exist_ok=True)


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
    def __init__(self, args: argparse.Namespace, log_fn: Callable[[str], None]):
        self.args = args
        self.log = log_fn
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

    def close(self) -> None:
        self._dispose_pipe()

    def _build_pipe(self) -> WanVideoPipeline:
        return build_pipe(self.args.model_root, self.args.tokenizer_path)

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
                self.log(
                    "[infer1000x3_Bserver] VRAM management is disabled for the loaded Wan pipeline. "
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
                self.log(
                    f"[infer1000x3_Bserver] LoRA hotload is unavailable ({type(exc).__name__}: {exc}). "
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
    return [pipe.vae_output_to_video(decoded[batch_index:batch_index + 1]) for batch_index in range(decoded.shape[0])]


def no_progress(iterable):
    return iterable


def infer_single_row(manager: PipelineManager, spec: LoraSpec, row: PromptRow, args: argparse.Namespace) -> list:
    pipe = manager.acquire(spec)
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
    videos = split_floatpoint_batch(pipe, decoded)
    if len(videos) != 1:
        raise ValueError(f"Expected one decoded video for prompt index {row.index}, got {len(videos)}")
    return videos[0]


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
        "execution_mode": "multi_gpu_single_sample",
        "backend_root": str(args.backend_root),
        "prompt_csv": str(args.prompt_csv),
        "lora_root": str(args.lora_root),
        "model_root": str(args.model_root),
        "tokenizer_path": str(args.tokenizer_path),
        "output_root": str(args.output_root),
        "worker_log_dir": str(args.worker_log_dir),
        "gpu_ids": list(args.gpu_ids),
        "worker_count": len(args.gpu_ids),
        "chunk_size": args.chunk_size,
        "start_index": args.start_index,
        "limit": args.limit,
        "overwrite": args.overwrite,
        "dry_run": args.dry_run,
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
    config_path = args.output_root / "infer1000x3_Bserver_run_config.json"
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
    print("[infer1000x3_Bserver] selected_prompts=", len(rows))
    print("[infer1000x3_Bserver] chunk_size=", args.chunk_size)
    print("[infer1000x3_Bserver] gpu_ids=", list(args.gpu_ids))
    print("[infer1000x3_Bserver] worker_count=", len(args.gpu_ids))
    print("[infer1000x3_Bserver] chunk_ranges=", chunk_ranges[:5], "..." if len(chunk_ranges) > 5 else "")
    print("[infer1000x3_Bserver] lora_order=", [spec.name for spec in lora_specs])


def print_resume_plan(rows: Sequence[PromptRow], lora_specs: Sequence[LoraSpec], resume_infos: dict[str, ResumeInfo]) -> None:
    for spec in lora_specs:
        resume_info = resume_infos[spec.name]
        next_index = None
        if resume_info.completed_prefix_count < len(rows):
            next_index = rows[resume_info.completed_prefix_count].index
        print(
            "[infer1000x3_Bserver] resume",
            {
                "lora": spec.name,
                "completed_prefix_count": resume_info.completed_prefix_count,
                "existing_outputs": len(resume_info.existing_output_names),
                "next_prompt_index": next_index,
            },
        )


def worker_args_payload(args: argparse.Namespace) -> dict:
    return {
        "backend_root": str(args.backend_root),
        "model_root": str(args.model_root),
        "tokenizer_path": str(args.tokenizer_path),
        "lora_alpha": args.lora_alpha,
        "height": args.height,
        "width": args.width,
        "num_frames": args.num_frames,
        "fps": args.fps,
        "num_inference_steps": args.num_inference_steps,
        "cfg_scale": args.cfg_scale,
        "sigma_shift": args.sigma_shift,
        "seed_base": args.seed_base,
        "tile_size": tuple(args.tile_size),
        "tile_stride": tuple(args.tile_stride),
        "quality": args.quality,
        "worker_log_dir": str(args.worker_log_dir),
    }


def worker_loop(
    worker_id: int,
    gpu_id: int,
    args_payload: dict,
    task_queue: mp.queues.Queue,
    result_queue: mp.queues.Queue,
) -> None:
    log_dir = Path(args_payload["worker_log_dir"])
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"gpu{gpu_id}.log"
    log_handle = log_path.open("a", encoding="utf-8", buffering=1)
    sys.stdout = log_handle
    sys.stderr = log_handle

    args = argparse.Namespace(**args_payload)
    args.backend_root = Path(args.backend_root)
    args.model_root = Path(args.model_root)
    args.tokenizer_path = Path(args.tokenizer_path)
    args.worker_log_dir = Path(args.worker_log_dir)
    manager = None
    try:
        torch.cuda.set_device(gpu_id)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        manager = PipelineManager(args, log_fn=lambda message: print(message, flush=True))
        print(f"[worker-{worker_id}] starting gpu={gpu_id}", flush=True)
        while True:
            task = task_queue.get()
            if task is None:
                print(f"[worker-{worker_id}] shutdown gpu={gpu_id}", flush=True)
                return
            spec = LoraSpec(
                name=task["spec_name"],
                lora_path=Path(task["lora_path"]),
                output_dir=Path(task["output_dir"]),
                suffix=task["suffix"],
            )
            row = PromptRow(
                index=task["row_index"],
                file_name=task["file_name"],
                prompt=task["prompt"],
            )
            save_path = Path(task["save_path"])
            try:
                frames = infer_single_row(manager, spec, row, args)
                write_video(frames, save_path, fps=args.fps, quality=args.quality)
                gc.collect()
                torch.cuda.empty_cache()
                result_queue.put(
                    {
                        "type": "done",
                        "worker_id": worker_id,
                        "gpu_id": gpu_id,
                        "phase_id": task["phase_id"],
                        "row_index": row.index,
                        "save_path": str(save_path),
                    }
                )
            except Exception as exc:
                result_queue.put(
                    {
                        "type": "error",
                        "worker_id": worker_id,
                        "gpu_id": gpu_id,
                        "phase_id": task["phase_id"],
                        "row_index": row.index,
                        "error": f"{type(exc).__name__}: {exc}",
                        "traceback": traceback.format_exc(),
                    }
                )
                return
    finally:
        if manager is not None:
            manager.close()
        log_handle.flush()
        log_handle.close()


def stop_workers(processes: Sequence[mp.Process], task_queue: mp.queues.Queue) -> None:
    for _ in processes:
        task_queue.put(None)
    for process in processes:
        process.join(timeout=5)
    for process in processes:
        if process.is_alive():
            process.terminate()
    for process in processes:
        process.join(timeout=5)


def launch_workers(args: argparse.Namespace, task_queue: mp.queues.Queue, result_queue: mp.queues.Queue) -> list[mp.Process]:
    ctx = mp.get_context("spawn")
    worker_payload = worker_args_payload(args)
    processes: list[mp.Process] = []
    for worker_id, gpu_id in enumerate(args.gpu_ids):
        process = ctx.Process(
            target=worker_loop,
            args=(worker_id, gpu_id, worker_payload, task_queue, result_queue),
            daemon=True,
        )
        process.start()
        processes.append(process)
    return processes


def run_phase(
    phase_id: int,
    chunk_start: int,
    chunk: Sequence[PromptRow],
    spec: LoraSpec,
    resume_info: ResumeInfo,
    args: argparse.Namespace,
    task_queue: mp.queues.Queue,
    result_queue: mp.queues.Queue,
    workers: Sequence[mp.Process],
    runtime: RuntimeState,
    overall: tqdm,
) -> None:
    chunk_label = f"{chunk[0].index}-{chunk[-1].index}"
    if not args.overwrite and chunk_start + len(chunk) <= resume_info.completed_prefix_count:
        runtime.skipped += len(chunk)
        overall.update(len(chunk))
        overall.set_postfix(generated=runtime.generated, skipped=runtime.skipped, failed=runtime.failed, workers=len(workers))
        tqdm.write(
            f"[infer1000x3_Bserver] resume-skip chunk={chunk_label} lora={spec.name} items={len(chunk)}"
        )
        return

    overall.set_description(f"{spec.name}:{chunk_label}")
    tqdm.write(
        f"[infer1000x3_Bserver] chunk={chunk_label} lora={spec.name} items={len(chunk)} "
        f"workers={len(workers)} output_dir={spec.output_dir}"
    )

    pending_count = 0
    for local_offset, row in enumerate(chunk):
        global_offset = chunk_start + local_offset
        save_path = output_path_for(row, spec)
        if not args.overwrite and (
            global_offset < resume_info.completed_prefix_count
            or save_path.name in resume_info.existing_output_names
            or output_exists(save_path)
        ):
            runtime.skipped += 1
            overall.update(1)
            continue
        task_queue.put(
            {
                "phase_id": phase_id,
                "phase_label": chunk_label,
                "spec_name": spec.name,
                "lora_path": str(spec.lora_path),
                "output_dir": str(spec.output_dir),
                "suffix": spec.suffix,
                "row_index": row.index,
                "file_name": row.file_name,
                "prompt": row.prompt,
                "save_path": str(save_path),
            }
        )
        pending_count += 1

    overall.set_postfix(generated=runtime.generated, skipped=runtime.skipped, failed=runtime.failed, workers=len(workers))
    if pending_count == 0:
        return

    completed = 0
    while completed < pending_count:
        try:
            message = result_queue.get(timeout=5)
        except queue.Empty:
            dead_workers = [process.pid for process in workers if not process.is_alive()]
            if dead_workers:
                raise RuntimeError(f"Worker exited unexpectedly during {spec.name}:{chunk_label}. Dead worker pids: {dead_workers}")
            continue

        if message.get("type") == "done":
            if message["phase_id"] != phase_id:
                raise RuntimeError(f"Received stale worker result for phase {message['phase_id']} while waiting for {phase_id}")
            runtime.generated += 1
            overall.update(1)
            overall.set_postfix(
                generated=runtime.generated,
                skipped=runtime.skipped,
                failed=runtime.failed,
                workers=len(workers),
            )
            tqdm.write(
                f"[infer1000x3_Bserver] gpu={message['gpu_id']} saved {message['save_path']}"
            )
            completed += 1
            continue

        if message.get("type") == "error":
            runtime.failed += 1
            raise RuntimeError(
                f"Worker {message['worker_id']} on gpu {message['gpu_id']} failed for prompt index "
                f"{message['row_index']} during {spec.name}:{chunk_label}\n{message['error']}\n{message['traceback']}"
            )

        raise RuntimeError(f"Unexpected worker message: {message}")


def run(args: argparse.Namespace) -> int:
    args.backend_root = args.backend_root.resolve()
    args.prompt_csv = args.prompt_csv.resolve()
    args.lora_root = args.lora_root.resolve()
    args.model_root = args.model_root.resolve()
    args.tokenizer_path = args.tokenizer_path.resolve()
    args.output_root = args.output_root.resolve()
    if args.worker_log_dir is None:
        args.worker_log_dir = args.output_root / "_worker_logs"
    args.worker_log_dir = args.worker_log_dir.resolve()

    lora_specs = default_lora_specs(args.output_root, args.lora_root)
    ensure_paths(args, lora_specs)
    if args.chunk_size <= 0:
        raise ValueError("--chunk-size must be >= 1")

    rows = load_prompts(args.prompt_csv, start_index=args.start_index, limit=args.limit)
    config_path = write_run_config(args, lora_specs, rows)

    print("[infer1000x3_Bserver] backend_root=", args.backend_root)
    print("[infer1000x3_Bserver] model_root=", args.model_root)
    print("[infer1000x3_Bserver] tokenizer_path=", args.tokenizer_path)
    print("[infer1000x3_Bserver] prompt_csv=", args.prompt_csv)
    print("[infer1000x3_Bserver] output_root=", args.output_root)
    print("[infer1000x3_Bserver] worker_log_dir=", args.worker_log_dir)
    print("[infer1000x3_Bserver] saved_run_config=", config_path)
    print_plan(args, rows, lora_specs)

    resume_infos = {spec.name: build_resume_info(rows, spec) for spec in lora_specs}
    print_resume_plan(rows, lora_specs, resume_infos)

    if args.dry_run:
        return 0

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. This script requires a GPU-enabled PyTorch runtime.")
    device_count = torch.cuda.device_count()
    required_device_count = max(args.gpu_ids) + 1
    if device_count < required_device_count:
        raise RuntimeError(
            f"Requested gpu ids {list(args.gpu_ids)} but only {device_count} CUDA device(s) are visible."
        )

    ctx = mp.get_context("spawn")
    task_queue = ctx.Queue()
    result_queue = ctx.Queue()
    workers: list[mp.Process] = []
    runtime = RuntimeState()
    total_jobs = len(rows) * len(lora_specs)
    overall = tqdm(total=total_jobs, desc="infer1000x3_Bserver", unit="video")

    try:
        workers = launch_workers(args, task_queue, result_queue)
        phase_id = 0
        for chunk_start in range(0, len(rows), args.chunk_size):
            chunk = rows[chunk_start:chunk_start + args.chunk_size]
            for spec in lora_specs:
                run_phase(
                    phase_id=phase_id,
                    chunk_start=chunk_start,
                    chunk=chunk,
                    spec=spec,
                    resume_info=resume_infos[spec.name],
                    args=args,
                    task_queue=task_queue,
                    result_queue=result_queue,
                    workers=workers,
                    runtime=runtime,
                    overall=overall,
                )
                phase_id += 1
    finally:
        if workers:
            stop_workers(workers, task_queue)
        overall.close()

    print(
        f"[infer1000x3_Bserver] done generated={runtime.generated} skipped={runtime.skipped} "
        f"failed={runtime.failed} workers={len(args.gpu_ids)}"
    )
    return 0


def main() -> None:
    mp.set_start_method("spawn", force=True)
    args = build_arg_parser().parse_args()
    raise SystemExit(run(args))


if __name__ == "__main__":
    main()
