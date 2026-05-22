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
            "Restart and launch the outlier raw fused-cache export across multiple GPUs, "
            "showing one aggregate tqdm progress bar while shard workers write to log files."
        )
    )
    parser.add_argument("--repo-root", type=Path, default=repo_root)
    parser.add_argument("--video-dir", type=Path, default=repo_root / "dataset/outlier/Clip")
    parser.add_argument("--caption-dir", type=Path, default=repo_root / "dataset/outlier/caption")
    parser.add_argument("--output-dir", type=Path, default=repo_root / "dataset/outlier_cache")
    parser.add_argument("--log-dir", type=Path, default=repo_root / "dataset/outlier_cache_logs")
    parser.add_argument("--gpus", type=str, default="0,1,2,3,4,5,6,7")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-frames", type=int, default=81)
    parser.add_argument("--video-num-threads", type=int, default=4)
    parser.add_argument("--progress-every", type=int, default=256)
    parser.add_argument("--poll-seconds", type=float, default=5.0)
    parser.add_argument("--restart", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--overwrite", action=argparse.BooleanOptionalAction, default=False)
    return parser.parse_args()


def _iter_records(video_dir: Path, caption_dir: Path) -> list[dict[str, str]]:
    records: list[dict[str, str]] = []
    for video_path in sorted(path for path in video_dir.rglob("*.webm") if path.is_file()):
        rel = video_path.relative_to(video_dir)
        candidates = [
            caption_dir / rel.with_suffix(".txt"),
            caption_dir / f"{video_path.stem}.txt",
            caption_dir / rel.parent / f"{video_path.stem}.txt",
        ]
        caption_path = next((candidate for candidate in candidates if candidate.exists()), None)
        if caption_path is None:
            raise FileNotFoundError(f"Caption file not found for {video_path}")
        records.append(
            {
                "video_id": video_path.stem,
                "video_path": str(video_path.resolve()),
                "caption_path": str(caption_path.resolve()),
            }
        )
    return records


def _kill_old_workers() -> None:
    subprocess.run(["pkill", "-f", "build_outlier_raw_fused_cache.py"], check=False)


def _cleanup_outputs(output_dir: Path, log_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    for path in output_dir.glob("*.pth"):
        path.unlink()
    for pattern in ("shard*.log", "shard*_summary.json", "shard*_failures.json", "progress_snapshot.json", "launcher.log", "manifest_shard*.jsonl"):
        for path in log_dir.glob(pattern):
            path.unlink()


def _write_manifests(video_dir: Path, caption_dir: Path, log_dir: Path, num_shards: int) -> tuple[int, list[Path]]:
    records = _iter_records(video_dir, caption_dir)
    manifest_paths: list[Path] = []
    shard_handles = []
    try:
        for shard_index in range(num_shards):
            path = log_dir / f"manifest_shard{shard_index}.jsonl"
            manifest_paths.append(path)
            shard_handles.append(path.open("w", encoding="utf-8"))
        for index, record in enumerate(records):
            shard_handles[index % num_shards].write(json.dumps(record, ensure_ascii=False) + "\n")
    finally:
        for handle in shard_handles:
            handle.close()
    return len(records), manifest_paths


def _launch_workers(args: argparse.Namespace, gpu_ids: list[str], manifest_paths: list[Path]) -> list[subprocess.Popen[bytes]]:
    procs: list[subprocess.Popen[bytes]] = []
    worker_script = args.repo_root / "build_outlier_raw_fused_cache.py"
    for shard_index, gpu_id in enumerate(gpu_ids):
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu_id
        log_path = args.log_dir / f"shard{shard_index}.log"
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
            str(args.log_dir / f"shard{shard_index}_summary.json"),
            "--failure-json",
            str(args.log_dir / f"shard{shard_index}_failures.json"),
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


def main() -> None:
    args = parse_args()
    gpu_ids = [gpu.strip() for gpu in args.gpus.split(",") if gpu.strip()]
    if not gpu_ids:
        raise ValueError("At least one GPU id is required")

    if args.restart:
        _kill_old_workers()
        time.sleep(2.0)
        _cleanup_outputs(args.output_dir, args.log_dir)

    total_clips, manifest_paths = _write_manifests(args.video_dir, args.caption_dir, args.log_dir, len(gpu_ids))
    print(
        {
            "total_clips": total_clips,
            "num_gpus": len(gpu_ids),
            "batch_size": args.batch_size,
            "max_frames": args.max_frames,
            "output_dir": str(args.output_dir),
            "log_dir": str(args.log_dir),
        },
        flush=True,
    )

    procs = _launch_workers(args, gpu_ids, manifest_paths)

    try:
        from tqdm.auto import tqdm
    except Exception:
        tqdm = None

    bar = (
        tqdm(total=total_clips, desc="outlier_cache", dynamic_ncols=True, mininterval=1.0)
        if tqdm is not None
        else None
    )
    last_count = 0

    try:
        while True:
            current_count = len(list(args.output_dir.glob("*.pth")))
            if bar is not None and current_count > last_count:
                bar.update(current_count - last_count)
                bar.set_postfix(batch=args.batch_size, frames=args.max_frames, gpus=len(gpu_ids))
            last_count = current_count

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
    final_count = len(list(args.output_dir.glob("*.pth")))
    print(
        {
            "final_count": final_count,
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
