#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Prepare disjoint manifest splits for remaining uncached outlier clips without deleting existing cache files."
    )
    parser.add_argument("--repo-root", type=Path, default=repo_root)
    parser.add_argument("--video-dir", type=Path, default=repo_root / "dataset/outlier/Clip")
    parser.add_argument("--caption-dir", type=Path, default=repo_root / "dataset/outlier/caption")
    parser.add_argument("--output-dir", type=Path, default=repo_root / "dataset/outlier_cache")
    parser.add_argument("--manifest-root", type=Path, required=True)
    parser.add_argument("--local-count", type=int, default=20000)
    parser.add_argument("--num-shards", type=int, default=8)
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


def _write_split(records: list[dict[str, str]], target_dir: Path, num_shards: int) -> list[Path]:
    target_dir.mkdir(parents=True, exist_ok=True)
    manifest_paths = [target_dir / f"manifest_shard{shard_index}.jsonl" for shard_index in range(num_shards)]
    handles = [path.open("w", encoding="utf-8") for path in manifest_paths]
    try:
        for index, record in enumerate(records):
            handles[index % num_shards].write(json.dumps(record, ensure_ascii=False) + "\n")
    finally:
        for handle in handles:
            handle.close()
    return manifest_paths


def main() -> None:
    args = parse_args()
    all_records = _iter_records(args.video_dir, args.caption_dir)
    remaining_records = [record for record in all_records if not (args.output_dir / f"{record['video_id']}.pth").exists()]

    local_count = min(args.local_count, len(remaining_records))
    local_records = remaining_records[:local_count]
    remote_records = remaining_records[local_count:]

    local_dir = args.manifest_root / "local_20000_batch24"
    remote_dir = args.manifest_root / "remote_remaining_batch24"
    _write_split(local_records, local_dir, args.num_shards)
    _write_split(remote_records, remote_dir, args.num_shards)

    summary = {
        "total_records": len(all_records),
        "already_cached": len(all_records) - len(remaining_records),
        "remaining_records": len(remaining_records),
        "local_records": len(local_records),
        "remote_records": len(remote_records),
        "num_shards": args.num_shards,
        "output_dir": str(args.output_dir.resolve()),
        "manifest_root": str(args.manifest_root.resolve()),
        "local_manifest_dir": str(local_dir.resolve()),
        "remote_manifest_dir": str(remote_dir.resolve()),
    }
    (args.manifest_root / "split_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
