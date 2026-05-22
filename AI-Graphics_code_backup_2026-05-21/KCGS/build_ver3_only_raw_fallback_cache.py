#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Any

import torch

from cache_wan_video_1024x512 import (
    WanVideoCacheBuilder,
    _default_local_model_root,
    _default_ucpe_root,
    _normalize_local_model_root,
    _normalize_video,
    _read_video,
    _resize_video,
)


def parse_args() -> argparse.Namespace:
    root = Path("/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic")
    repo = root / "repos/KCGS"
    parser = argparse.ArgumentParser(
        description=(
            "Build cache2 entries only for clips that are in the current ver3 inlier set "
            "but not in ver2 inliers and not available in the resize512 source cache."
        )
    )
    parser.add_argument("--ver2-csv", type=Path, default=repo / "random_sampling_ver2.csv")
    parser.add_argument("--ver3-csv", type=Path, default=repo / "random_sampling_ver3.csv")
    parser.add_argument(
        "--source-cache-dir",
        type=Path,
        default=root / "datasets/cache/cache-Wan2.1-T2V-1.3B-resize512-train",
    )
    parser.add_argument("--output-dir", type=Path, default=repo / "dataset/cache2")
    parser.add_argument("--local-video-root", type=Path, default=root / "datasets/Clip")
    parser.add_argument("--local-caption-root", type=Path, default=root / "datasets/caption")
    parser.add_argument(
        "--remote-video-prefix",
        type=str,
        default="/mnt/ssd_nas2/Workspace2/dataset2/Clip",
    )
    parser.add_argument(
        "--remote-caption-prefix",
        type=str,
        default="/mnt/ssd_nas2/Workspace2/dataset2/caption",
    )
    parser.add_argument("--expected-width", type=int, default=1024)
    parser.add_argument("--expected-height", type=int, default=512)
    parser.add_argument("--video-num-threads", type=int, default=4)
    parser.add_argument(
        "--ucpe-root",
        type=Path,
        default=_default_ucpe_root(),
        help="UCPE_VR180 repo root used for Wan pipeline imports.",
    )
    parser.add_argument(
        "--local-model-root",
        type=Path,
        default=None,
        help="Root containing ./<model_id>/... local model files. Defaults to <ucpe-root>/models.",
    )
    parser.add_argument("--model-id", type=str, default="Wan-AI/Wan2.1-T2V-1.3B")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--overwrite", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--max-clips", type=int, default=None)
    parser.add_argument("--progress-every", type=int, default=25)
    parser.add_argument("--summary-json", type=Path, default=None)
    parser.add_argument("--failure-json", type=Path, default=None)
    return parser.parse_args()


def read_ver2_inlier_set(csv_path: Path) -> set[str]:
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames or []
        if "clip_name" not in columns or "inlier/outlier" not in columns:
            raise ValueError(f"Unexpected ver2 columns: {columns}")
        return {
            row["clip_name"].strip()
            for row in reader
            if row["clip_name"].strip() and row["inlier/outlier"].strip().lower() == "inlier"
        }


def read_ver3_rows(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames or []
        expected = ["Clip_path", "Caption_path", "inlier/outlier"]
        if columns != expected:
            raise ValueError(f"Unexpected ver3 columns: {columns}")
        return list(reader)


def remote_to_local(path_text: str, *, remote_prefix: str, local_root: Path) -> Path:
    normalized = path_text.strip()
    if not normalized:
        raise ValueError("Empty remote path")
    if normalized.startswith(remote_prefix.rstrip("/") + "/"):
        suffix = normalized[len(remote_prefix.rstrip("/")) + 1 :]
        return (local_root / suffix).resolve()

    path = Path(normalized)
    if path.exists():
        return path.resolve()

    raise FileNotFoundError(f"Could not map remote path to local path: {path_text}")


def build_targets(args: argparse.Namespace) -> list[dict[str, str]]:
    ver2_inliers = read_ver2_inlier_set(args.ver2_csv.resolve())
    source_index = {path.stem for path in args.source_cache_dir.resolve().glob("*.pth")}

    targets: list[dict[str, str]] = []
    for row in read_ver3_rows(args.ver3_csv.resolve()):
        label = (row.get("inlier/outlier") or "").strip().lower()
        if label != "inlier":
            continue
        clip_name = Path((row.get("Clip_path") or "").strip()).stem
        if not clip_name:
            continue
        if clip_name in ver2_inliers:
            continue
        if clip_name in source_index:
            continue
        targets.append(
            {
                "clip_name": clip_name,
                "remote_clip_path": row["Clip_path"].strip(),
                "remote_caption_path": row["Caption_path"].strip(),
            }
        )

    if args.num_shards <= 0:
        raise ValueError(f"num_shards must be positive, got {args.num_shards}")
    if not (0 <= args.shard_index < args.num_shards):
        raise ValueError(f"shard_index must be in [0, {args.num_shards - 1}], got {args.shard_index}")

    targets = [target for idx, target in enumerate(targets) if idx % args.num_shards == args.shard_index]
    if args.max_clips is not None:
        if args.max_clips < 0:
            raise ValueError(f"max_clips must be non-negative, got {args.max_clips}")
        targets = targets[: args.max_clips]
    return targets


def atomic_torch_save(payload: dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + f".tmp.{os.getpid()}")
    torch.save(payload, tmp_path)
    tmp_path.replace(output_path)


def atomic_write_json(payload: dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + f".tmp.{os.getpid()}")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_path.replace(output_path)


def build_output_payload(
    *,
    clip_name: str,
    input_latents: torch.Tensor,
    context: torch.Tensor,
    caption: str,
    local_caption_path: Path,
    local_video_path: Path,
) -> dict[str, Any]:
    dtype = input_latents.dtype if torch.is_tensor(input_latents) else torch.bfloat16
    return {
        "input_latents": input_latents.contiguous(),
        "context": context.contiguous(),
        "caption": caption,
        "caption_path": str(local_caption_path),
        "video_id": clip_name,
        "clip_name": clip_name,
        "source_cache_path": str(local_video_path),
        "source_cache_keys": ["raw_video_fallback"],
        "stereo_strength": torch.tensor(0.0, dtype=dtype),
        "cache_schema": "wan21_fused_stereo_latent_caption_cache_v1",
        "latent_layout": "fused_1024x512_from_raw_video",
        "latent_num_frames": int(input_latents.shape[1]),
        "source_width": 1024,
        "source_height": 512,
    }


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    targets = build_targets(args)
    print(
        json.dumps(
            {
                "selected_targets": len(targets),
                "output_dir": str(output_dir),
                "shard_index": args.shard_index,
                "num_shards": args.num_shards,
                "device": args.device,
            },
            ensure_ascii=False,
        )
    )

    if not targets:
        summary = {
            "selected_targets": 0,
            "processed": 0,
            "skipped_existing": 0,
            "failed": 0,
            "output_dir": str(output_dir),
            "shard_index": args.shard_index,
            "num_shards": args.num_shards,
        }
        if args.summary_json is not None:
            atomic_write_json(summary, args.summary_json.resolve())
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    local_model_root = _normalize_local_model_root(
        (args.local_model_root or _default_local_model_root(ucpe_root=args.ucpe_root, model_id=args.model_id)),
        args.model_id,
    )
    builder = WanVideoCacheBuilder(
        ucpe_root=args.ucpe_root,
        local_model_root=local_model_root,
        model_id=args.model_id,
        device=args.device,
    )
    builder.pipe.enable_cpu_offload()

    processed = 0
    skipped_existing = 0
    failures: list[dict[str, str]] = []

    for idx, target in enumerate(targets, start=1):
        clip_name = target["clip_name"]
        output_path = output_dir / f"{clip_name}.pth"
        if output_path.exists() and not args.overwrite:
            skipped_existing += 1
            if idx % args.progress_every == 0 or idx == len(targets):
                print(
                    f"[{idx}/{len(targets)}] skipped_existing={skipped_existing} "
                    f"processed={processed} failed={len(failures)}"
                )
            continue

        try:
            local_video_path = remote_to_local(
                target["remote_clip_path"],
                remote_prefix=args.remote_video_prefix,
                local_root=args.local_video_root.resolve(),
            )
            local_caption_path = remote_to_local(
                target["remote_caption_path"],
                remote_prefix=args.remote_caption_prefix,
                local_root=args.local_caption_root.resolve(),
            )
            caption = local_caption_path.read_text(encoding="utf-8").strip()
            if not caption:
                raise ValueError(f"Empty caption text: {local_caption_path}")

            video, _fps = _read_video(local_video_path, num_threads=args.video_num_threads)
            if video.ndim != 4 or video.shape[-1] != 3:
                raise ValueError(f"Expected RGB video with shape [T,H,W,3], got {tuple(video.shape)}")

            _frames, height, width, _channels = video.shape
            if (width, height) != (args.expected_width, args.expected_height):
                video = _resize_video(video, width=args.expected_width, height=args.expected_height)

            video_tensor = _normalize_video(video).to(dtype=builder.pipe.torch_dtype)
            context = builder.encode_context(caption)
            input_latents = builder.encode_video_latents(video_tensor)

            payload = build_output_payload(
                clip_name=clip_name,
                input_latents=input_latents,
                context=context,
                caption=caption,
                local_caption_path=local_caption_path,
                local_video_path=local_video_path,
            )
            atomic_torch_save(payload, output_path)
            processed += 1

            if idx % args.progress_every == 0 or idx == len(targets):
                print(
                    f"[{idx}/{len(targets)}] processed={processed} skipped_existing={skipped_existing} "
                    f"failed={len(failures)} last={clip_name} latents={tuple(input_latents.shape)}"
                )
        except Exception as exc:
            failures.append(
                {
                    "clip_name": clip_name,
                    "remote_clip_path": target["remote_clip_path"],
                    "remote_caption_path": target["remote_caption_path"],
                    "error": str(exc),
                }
            )
            print(
                f"[{idx}/{len(targets)}] failed={clip_name} error={exc}",
                flush=True,
            )

    summary = {
        "selected_targets": len(targets),
        "processed": processed,
        "skipped_existing": skipped_existing,
        "failed": len(failures),
        "output_dir": str(output_dir),
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
        "device": args.device,
    }
    if args.summary_json is not None:
        atomic_write_json(summary, args.summary_json.resolve())
    if args.failure_json is not None:
        atomic_write_json(failures, args.failure_json.resolve())
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
