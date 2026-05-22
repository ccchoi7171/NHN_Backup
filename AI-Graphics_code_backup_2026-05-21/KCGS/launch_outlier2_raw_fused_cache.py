#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover
    tqdm = None

DEFAULT_VIDEO_SUFFIXES = (".webm", ".mp4", ".mkv", ".mov", ".avi")


@dataclass(frozen=True)
class LaunchRecord:
    video_id: str
    video_path: Path
    caption_path: Path
    size_bytes: int


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description=(
            "Launch corrected outlier2 latent cache export across 8 GPUs. "
            "Uses the fixed build_outlier_raw_fused_cache.py worker so payload tensors are cloned "
            "into isolated storage before save, preventing the previous oversized-cache bug."
        )
    )
    parser.add_argument("--repo-root", type=Path, default=repo_root)
    parser.add_argument("--worker-script", type=Path, default=repo_root / "build_outlier_raw_fused_cache.py")
    parser.add_argument("--video-dir", type=Path, default=repo_root / "dataset/outlier2/Clip")
    parser.add_argument("--caption-dir", type=Path, default=repo_root / "dataset/outlier2/caption")
    parser.add_argument("--output-dir", type=Path, default=repo_root / "dataset/outlier_cache2")
    parser.add_argument("--log-dir", type=Path, default=repo_root / "dataset/outlier_cache2_logs")
    parser.add_argument("--caption-extension", type=str, default=".txt")
    parser.add_argument("--video-suffixes", type=str, default=",".join(DEFAULT_VIDEO_SUFFIXES))
    parser.add_argument("--gpus", type=str, default="0,1,2,3,4,5,6,7")
    parser.add_argument("--batch-size", type=int, default=20, help="Per-GPU batch size. 20 default; raise to 24 if VRAM allows.")
    parser.add_argument("--max-frames", type=int, default=81)
    parser.add_argument("--video-num-threads", type=int, default=8)
    parser.add_argument("--progress-every", type=int, default=128)
    parser.add_argument("--poll-seconds", type=float, default=5.0)
    parser.add_argument("--sample-offset", type=int, default=0)
    parser.add_argument("--max-clips", type=int, default=None)
    parser.add_argument("--overwrite", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--reset-output", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--cleanup-tmp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dry-run", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--label", type=str, default="outlier_cache2")
    parser.add_argument("--model-id", type=str, default="Wan-AI/Wan2.1-T2V-1.3B")
    parser.add_argument("--ucpe-root", type=Path, default=None)
    parser.add_argument("--local-model-root", type=Path, default=None)
    parser.add_argument("--cpu-offload", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--manifest-balance",
        type=str,
        default="size-desc",
        choices=("size-desc", "round-robin", "name"),
        help="How to distribute clips across GPUs. size-desc greedily balances shard load.",
    )
    return parser.parse_args()


def _iter_records(
    video_dir: Path,
    caption_dir: Path,
    *,
    caption_extension: str,
    video_suffixes: Sequence[str],
) -> list[LaunchRecord]:
    suffixes = {suffix.lower() for suffix in video_suffixes}
    records: list[LaunchRecord] = []
    for video_path in sorted(path for path in video_dir.rglob("*") if path.is_file() and path.suffix.lower() in suffixes):
        rel = video_path.relative_to(video_dir)
        candidates = [
            caption_dir / rel.with_suffix(caption_extension),
            caption_dir / f"{video_path.stem}{caption_extension}",
            caption_dir / rel.parent / f"{video_path.stem}{caption_extension}",
        ]
        caption_path = next((candidate for candidate in candidates if candidate.exists()), None)
        if caption_path is None:
            raise FileNotFoundError(f"Caption file not found for {video_path}")
        records.append(
            LaunchRecord(
                video_id=video_path.stem,
                video_path=video_path.resolve(),
                caption_path=caption_path.resolve(),
                size_bytes=int(video_path.stat().st_size),
            )
        )
    return records


def _apply_selection(records: list[LaunchRecord], *, sample_offset: int, max_clips: int | None) -> list[LaunchRecord]:
    if sample_offset < 0:
        raise ValueError(f"sample_offset must be non-negative, got {sample_offset}")
    if max_clips is not None and max_clips < 0:
        raise ValueError(f"max_clips must be non-negative, got {max_clips}")
    records = records[sample_offset:]
    if max_clips is not None:
        records = records[:max_clips]
    return records


def _cleanup_tmp_files(output_dir: Path) -> int:
    removed = 0
    for path in output_dir.glob("*.tmp.*"):
        path.unlink(missing_ok=True)
        removed += 1
    return removed


def _reset_output_dir(output_dir: Path, log_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    for path in output_dir.glob("*.pth"):
        path.unlink()
    for path in output_dir.glob("*.tmp.*"):
        path.unlink(missing_ok=True)
    for pattern in ("manifest_shard*.jsonl", "shard*.log", "shard*_summary.json", "shard*_failures.json"):
        for path in log_dir.glob(pattern):
            path.unlink(missing_ok=True)


def _write_manifests(records: list[LaunchRecord], manifest_dir: Path, num_shards: int, mode: str) -> tuple[list[Path], list[dict[str, int]]]:
    manifest_dir.mkdir(parents=True, exist_ok=True)
    shard_paths = [manifest_dir / f"manifest_shard{idx}.jsonl" for idx in range(num_shards)]
    shard_records: list[list[LaunchRecord]] = [[] for _ in range(num_shards)]
    shard_sizes = [0 for _ in range(num_shards)]

    if mode == "name":
        ordered = sorted(records, key=lambda record: record.video_id)
        for idx, record in enumerate(ordered):
            shard_idx = idx % num_shards
            shard_records[shard_idx].append(record)
            shard_sizes[shard_idx] += record.size_bytes
    elif mode == "round-robin":
        for idx, record in enumerate(records):
            shard_idx = idx % num_shards
            shard_records[shard_idx].append(record)
            shard_sizes[shard_idx] += record.size_bytes
    else:
        ordered = sorted(records, key=lambda record: (-record.size_bytes, record.video_id))
        for record in ordered:
            shard_idx = min(range(num_shards), key=lambda idx: (shard_sizes[idx], len(shard_records[idx]), idx))
            shard_records[shard_idx].append(record)
            shard_sizes[shard_idx] += record.size_bytes

    stats: list[dict[str, int]] = []
    for shard_idx, path in enumerate(shard_paths):
        with path.open("w", encoding="utf-8") as handle:
            for record in shard_records[shard_idx]:
                handle.write(
                    json.dumps(
                        {
                            "video_id": record.video_id,
                            "video_path": str(record.video_path),
                            "caption_path": str(record.caption_path),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        stats.append(
            {
                "shard_index": shard_idx,
                "records": len(shard_records[shard_idx]),
                "video_bytes": shard_sizes[shard_idx],
            }
        )
    return shard_paths, stats


def _launch_workers(args: argparse.Namespace, gpu_ids: list[str], manifest_paths: list[Path]) -> list[subprocess.Popen[bytes]]:
    procs: list[subprocess.Popen[bytes]] = []
    for shard_index, gpu_id in enumerate(gpu_ids):
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu_id
        log_path = args.log_dir / f"shard{shard_index}.log"
        log_handle = open(log_path, "wb")
        cmd = [
            sys.executable,
            str(args.worker_script),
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
            "--device",
            "cuda:0",
            "--model-id",
            args.model_id,
        ]
        if args.ucpe_root is not None:
            cmd.extend(["--ucpe-root", str(args.ucpe_root)])
        if args.local_model_root is not None:
            cmd.extend(["--local-model-root", str(args.local_model_root)])
        if args.cpu_offload:
            cmd.append("--cpu-offload")
        if args.overwrite:
            cmd.append("--overwrite")
        proc = subprocess.Popen(
            cmd,
            cwd=str(args.repo_root),
            env=env,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
        )
        procs.append(proc)
    return procs


def _tail_text(path: Path, lines: int = 20) -> str:
    if not path.exists():
        return ""
    text = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    return "\n".join(text[-lines:])


def main() -> None:
    args = parse_args()
    args.repo_root = args.repo_root.resolve()
    args.worker_script = args.worker_script.resolve()
    args.video_dir = args.video_dir.resolve()
    args.caption_dir = args.caption_dir.resolve()
    args.output_dir = args.output_dir.resolve()
    args.log_dir = args.log_dir.resolve()

    gpu_ids = [gpu.strip() for gpu in args.gpus.split(",") if gpu.strip()]
    if not gpu_ids:
        raise ValueError("At least one GPU id is required")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.log_dir.mkdir(parents=True, exist_ok=True)
    if args.reset_output:
        _reset_output_dir(args.output_dir, args.log_dir)
    elif args.cleanup_tmp:
        removed = _cleanup_tmp_files(args.output_dir)
        if removed:
            print(json.dumps({"removed_tmp_files": removed, "output_dir": str(args.output_dir)}, ensure_ascii=False), flush=True)

    video_suffixes = tuple(suffix.strip() for suffix in args.video_suffixes.split(",") if suffix.strip())
    records = _iter_records(
        args.video_dir,
        args.caption_dir,
        caption_extension=args.caption_extension,
        video_suffixes=video_suffixes,
    )
    records = _apply_selection(records, sample_offset=args.sample_offset, max_clips=args.max_clips)
    manifest_paths, shard_stats = _write_manifests(records, args.log_dir, len(gpu_ids), args.manifest_balance)

    total_clips = len(records)
    existing_completed = len(list(args.output_dir.glob("*.pth"))) if args.output_dir.exists() else 0
    startup_payload = {
        "total_clips": total_clips,
        "existing_completed": existing_completed,
        "num_gpus": len(gpu_ids),
        "gpus": gpu_ids,
        "batch_size": args.batch_size,
        "max_frames": args.max_frames,
        "video_num_threads": args.video_num_threads,
        "output_dir": str(args.output_dir),
        "log_dir": str(args.log_dir),
        "manifest_balance": args.manifest_balance,
        "worker_script": str(args.worker_script),
        "shard_stats": shard_stats,
    }
    print(json.dumps(startup_payload, ensure_ascii=False), flush=True)

    if args.dry_run:
        return

    procs = _launch_workers(args, gpu_ids, manifest_paths)
    bar = None
    if tqdm is not None:
        bar = tqdm(
            total=total_clips,
            initial=min(existing_completed, total_clips),
            desc=args.label,
            dynamic_ncols=True,
            mininterval=1.0,
        )
    last_completed = min(existing_completed, total_clips)

    try:
        while True:
            current_completed = min(len(list(args.output_dir.glob("*.pth"))), total_clips)
            if bar is not None and current_completed > last_completed:
                bar.update(current_completed - last_completed)
                bar.set_postfix(gpus=len(gpu_ids), batch=args.batch_size, frames=args.max_frames, refresh=False)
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
    success = all(code == 0 for code in exit_codes)
    final_completed = min(len(list(args.output_dir.glob("*.pth"))), total_clips)
    final_payload = {
        "final_completed": final_completed,
        "total_clips": total_clips,
        "exit_codes": exit_codes,
        "success": success,
    }
    print(json.dumps(final_payload, ensure_ascii=False, indent=2), flush=True)

    if not success:
        for shard_index, code in enumerate(exit_codes):
            if code != 0:
                log_path = args.log_dir / f"shard{shard_index}.log"
                print(f"--- shard{shard_index} failed (exit={code}) log tail ---", flush=True)
                print(_tail_text(log_path, lines=40), flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
