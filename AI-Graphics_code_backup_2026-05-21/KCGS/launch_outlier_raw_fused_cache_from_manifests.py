#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description=(
            "Launch the outlier raw fused-cache export from prebuilt manifest_shard*.jsonl files, "
            "without regenerating manifests or deleting existing cache files."
        )
    )
    parser.add_argument("--repo-root", type=Path, default=repo_root)
    parser.add_argument("--manifest-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=repo_root / "dataset/outlier_cache")
    parser.add_argument("--log-dir", type=Path, default=None)
    parser.add_argument("--gpus", type=str, default="0,1,2,3,4,5,6,7")
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--max-frames", type=int, default=81)
    parser.add_argument("--video-num-threads", type=int, default=4)
    parser.add_argument("--progress-every", type=int, default=256)
    parser.add_argument("--poll-seconds", type=float, default=5.0)
    parser.add_argument("--overwrite", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--label", type=str, default="outlier_cache_split")
    return parser.parse_args()


def _load_manifest_paths(manifest_dir: Path, num_shards: int) -> list[Path]:
    paths = [manifest_dir / f"manifest_shard{shard_index}.jsonl" for shard_index in range(num_shards)]
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing manifest shard files: {missing}")
    return paths


def _load_video_ids(manifest_paths: list[Path]) -> list[str]:
    video_ids: list[str] = []
    for path in manifest_paths:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = json.loads(line)
                video_ids.append(record["video_id"])
    return video_ids


def _launch_workers(args: argparse.Namespace, gpu_ids: list[str], manifest_paths: list[Path], log_dir: Path) -> list[subprocess.Popen[bytes]]:
    procs: list[subprocess.Popen[bytes]] = []
    worker_script = args.repo_root / "build_outlier_raw_fused_cache.py"
    for shard_index, gpu_id in enumerate(gpu_ids):
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu_id
        log_path = log_dir / f"shard{shard_index}.log"
        log_handle = open(log_path, "wb")
        cmd = [
            sys.executable,
            str(worker_script),
            "--records-jsonl",
            str(manifest_paths[shard_index]),
            "--output-dir",
            str(args.output_dir),
            "--batch-size",
            str(args.batch_size),
            "--max-frames",
            str(args.max_frames),
            "--video-num-threads",
            str(args.video_num_threads),
            "--progress-every",
            str(args.progress_every),
            "--summary-json",
            str(log_dir / f"shard{shard_index}_summary.json"),
            "--failure-json",
            str(log_dir / f"shard{shard_index}_failures.json"),
        ]
        if args.overwrite:
            cmd.append("--overwrite")
        proc = subprocess.Popen(
            cmd,
            cwd=str(args.repo_root.parent.parent.parent),
            env=env,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
        )
        procs.append(proc)
    return procs


def _count_completed(video_ids: list[str], output_dir: Path) -> int:
    return sum(1 for video_id in video_ids if (output_dir / f"{video_id}.pth").exists())


def main() -> None:
    args = parse_args()
    gpu_ids = [gpu.strip() for gpu in args.gpus.split(",") if gpu.strip()]
    if not gpu_ids:
        raise ValueError("At least one GPU id is required")

    log_dir = args.log_dir or args.manifest_dir
    log_dir.mkdir(parents=True, exist_ok=True)
    manifest_paths = _load_manifest_paths(args.manifest_dir, len(gpu_ids))
    video_ids = _load_video_ids(manifest_paths)
    total_clips = len(video_ids)
    initial_completed = _count_completed(video_ids, args.output_dir)

    print(
        {
            "total_clips": total_clips,
            "initial_completed": initial_completed,
            "num_gpus": len(gpu_ids),
            "batch_size": args.batch_size,
            "max_frames": args.max_frames,
            "manifest_dir": str(args.manifest_dir),
            "output_dir": str(args.output_dir),
            "log_dir": str(log_dir),
        },
        flush=True,
    )

    procs = _launch_workers(args, gpu_ids, manifest_paths, log_dir)

    try:
        from tqdm.auto import tqdm
    except Exception:
        tqdm = None

    bar = (
        tqdm(
            total=total_clips,
            initial=initial_completed,
            desc=args.label,
            dynamic_ncols=True,
            mininterval=1.0,
        )
        if tqdm is not None
        else None
    )
    last_completed = initial_completed

    try:
        while True:
            current_completed = _count_completed(video_ids, args.output_dir)
            if bar is not None and current_completed > last_completed:
                bar.update(current_completed - last_completed)
                bar.set_postfix(batch=args.batch_size, frames=args.max_frames, gpus=len(gpu_ids))
            last_completed = current_completed

            all_done = all(proc.poll() is not None for proc in procs)
            if all_done:
                break
            time.sleep(args.poll_seconds)
    except KeyboardInterrupt:
        for proc in procs:
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
        raise
    finally:
        if bar is not None:
            bar.close()

    exit_codes = [proc.wait() for proc in procs]
    final_completed = _count_completed(video_ids, args.output_dir)
    print(
        {
            "final_completed": final_completed,
            "total_clips": total_clips,
            "exit_codes": exit_codes,
            "success": all(code == 0 for code in exit_codes),
        },
        flush=True,
    )

    if not all(code == 0 for code in exit_codes):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
