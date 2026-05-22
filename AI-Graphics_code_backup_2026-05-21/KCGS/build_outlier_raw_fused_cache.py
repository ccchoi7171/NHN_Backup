#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from cache_wan_video_1024x512 import (
    DEFAULT_VIDEO_SUFFIXES,
    WanVideoCacheBuilder,
    _default_local_model_root,
    _default_ucpe_root,
    _normalize_local_model_root,
    _normalize_video,
    _resize_video,
)


@dataclass(frozen=True)
class CacheRecord:
    video_id: str
    video_path: Path
    caption_path: Path


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parent
    dataset_root = repo_root / "dataset/outlier"
    parser = argparse.ArgumentParser(
        description=(
            "Build Wan2.1 fused cache files directly from raw SBS clip+caption pairs. "
            "Each output payload follows the same key structure as KCGS dataset/cache and dataset/cache2, "
            "but input_latents are encoded from a fused 1024x512 clip reconstructed from raw SBS video."
        )
    )
    parser.add_argument("--video-dir", type=Path, default=dataset_root / "Clip")
    parser.add_argument("--caption-dir", type=Path, default=dataset_root / "caption")
    parser.add_argument("--output-dir", type=Path, default=repo_root / "dataset/outlier_cache")
    parser.add_argument("--records-jsonl", type=Path, default=None)
    parser.add_argument("--caption-extension", type=str, default=".txt")
    parser.add_argument("--video-suffixes", type=str, default=",".join(DEFAULT_VIDEO_SUFFIXES))
    parser.add_argument("--expected-width", type=int, default=1024)
    parser.add_argument("--expected-height", type=int, default=512)
    parser.add_argument("--video-num-threads", type=int, default=4)
    parser.add_argument("--max-frames", type=int, default=81)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--cpu-offload", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--layout",
        type=str,
        default="sbs",
        choices=("sbs",),
        help="Raw clip layout. Current outlier dataset is side-by-side stereo.",
    )
    parser.add_argument("--video-ids-path", type=Path, default=None)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--sample-offset", type=int, default=0)
    parser.add_argument("--max-clips", type=int, default=None)
    parser.add_argument("--overwrite", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--continue-on-error", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dry-run", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--progress-every", type=int, default=25)
    parser.add_argument("--summary-json", type=Path, default=None)
    parser.add_argument("--failure-json", type=Path, default=None)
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
    return parser.parse_args()


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip()


def _read_video(
    path: Path,
    *,
    num_threads: int,
    width: int,
    height: int,
    max_frames: int | None,
) -> tuple[np.ndarray, float]:
    try:
        from decord import VideoReader, cpu

        vr = VideoReader(
            str(path),
            ctx=cpu(0),
            width=width,
            height=height,
            num_threads=max(1, int(num_threads)),
        )
        frame_count = len(vr) if max_frames in (None, 0) else min(len(vr), int(max_frames))
        video = vr.get_batch(range(frame_count)).asnumpy()
        fps = float(vr.get_avg_fps())
        return video, fps
    except Exception:
        import imageio.v2 as imageio

        reader = imageio.get_reader(str(path), format="ffmpeg")
        meta = reader.get_meta_data()
        fps = float(meta.get("fps", 0.0) or 0.0)
        frames = []
        target_frames = None if max_frames in (None, 0) else int(max_frames)
        for idx, frame in enumerate(reader):
            frames.append(frame)
            if target_frames is not None and idx + 1 >= target_frames:
                break
        reader.close()
        if not frames:
            raise RuntimeError(f"Video file has no decodable frames: {path}")
        video = np.stack(frames, axis=0)
        if (video.shape[2], video.shape[1]) != (width, height):
            video = _resize_video(video, width=width, height=height)
        return video, fps


def _split_sbs_video(video: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if video.ndim != 4 or video.shape[-1] != 3:
        raise ValueError(f"Expected RGB video tensor [T,H,W,3], got shape {tuple(video.shape)}")
    width = int(video.shape[2])
    if width % 2 != 0:
        raise ValueError(f"Expected even SBS width, got {width}")
    half = width // 2
    return video[:, :, :half, :], video[:, :, half:, :]


def _make_fused_1024x512_video(stereo_video: np.ndarray) -> np.ndarray:
    left_video, right_video = _split_sbs_video(stereo_video)
    if left_video.shape[1:3] != right_video.shape[1:3]:
        raise ValueError(
            f"Stereo halves do not share the same shape: left={left_video.shape[1:3]} right={right_video.shape[1:3]}"
        )
    return np.concatenate([left_video, right_video], axis=2)


def _load_records(
    *,
    video_dir: Path,
    caption_dir: Path,
    caption_extension: str,
    video_suffixes: Sequence[str],
) -> list[CacheRecord]:
    video_dir = video_dir.resolve()
    caption_dir = caption_dir.resolve()
    suffixes = {suffix.lower() for suffix in video_suffixes}
    records: list[CacheRecord] = []

    for video_path in sorted(path for path in video_dir.rglob("*") if path.is_file() and path.suffix.lower() in suffixes):
        rel = video_path.relative_to(video_dir)
        candidates = [
            caption_dir / rel.with_suffix(caption_extension),
            caption_dir / f"{video_path.stem}{caption_extension}",
            caption_dir / rel.parent / f"{video_path.stem}{caption_extension}",
        ]
        caption_path = next((candidate for candidate in candidates if candidate.exists()), None)
        if caption_path is None:
            tried = "\n- ".join(str(candidate) for candidate in candidates)
            raise FileNotFoundError(f"Caption file not found for {video_path}. Tried:\n- {tried}")
        records.append(
            CacheRecord(
                video_id=video_path.stem,
                video_path=video_path.resolve(),
                caption_path=caption_path.resolve(),
            )
        )

    return records


def _load_records_jsonl(path: Path) -> list[CacheRecord]:
    records: list[CacheRecord] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            records.append(
                CacheRecord(
                    video_id=str(row["video_id"]),
                    video_path=Path(row["video_path"]).resolve(),
                    caption_path=Path(row["caption_path"]).resolve(),
                )
            )
    return records


def _read_video_ids_file(path: Path) -> set[str]:
    with path.open("r", encoding="utf-8") as handle:
        return {line.strip() for line in handle if line.strip()}


def _apply_selection(
    records: list[CacheRecord],
    *,
    video_ids_path: Path | None,
    shard_index: int,
    num_shards: int,
    sample_offset: int,
    max_clips: int | None,
) -> list[CacheRecord]:
    if video_ids_path is not None:
        allowed = _read_video_ids_file(video_ids_path.resolve())
        records = [record for record in records if record.video_id in allowed]

    if num_shards <= 0:
        raise ValueError(f"num_shards must be positive, got {num_shards}")
    if not (0 <= shard_index < num_shards):
        raise ValueError(f"shard_index must be in [0, {num_shards - 1}], got {shard_index}")
    records = [record for idx, record in enumerate(records) if idx % num_shards == shard_index]

    if sample_offset < 0:
        raise ValueError(f"sample_offset must be non-negative, got {sample_offset}")
    records = records[sample_offset:]

    if max_clips is not None:
        if max_clips < 0:
            raise ValueError(f"max_clips must be non-negative, got {max_clips}")
        records = records[:max_clips]
    return records


def _atomic_torch_save(payload: dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + f".tmp.{os.getpid()}")
    torch.save(payload, tmp_path)
    tmp_path.replace(output_path)


def _atomic_write_json(payload: Any, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + f".tmp.{os.getpid()}")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_path.replace(output_path)


def _chunked(records: list[CacheRecord], batch_size: int) -> list[list[CacheRecord]]:
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    return [records[idx: idx + batch_size] for idx in range(0, len(records), batch_size)]


def _tensor_nbytes(tensor: torch.Tensor) -> int:
    return int(tensor.element_size() * tensor.numel())


def _storage_nbytes(tensor: torch.Tensor) -> int:
    storage = tensor.untyped_storage() if hasattr(tensor, "untyped_storage") else tensor.storage()
    return int(storage.nbytes())


def _clone_tensor_for_payload(tensor: torch.Tensor) -> torch.Tensor:
    cloned = tensor.detach().contiguous().clone()
    tensor_bytes = _tensor_nbytes(cloned)
    storage_bytes = _storage_nbytes(cloned)
    storage_offset = int(cloned.storage_offset()) if hasattr(cloned, "storage_offset") else 0
    if storage_bytes != tensor_bytes or storage_offset != 0 or not cloned.is_contiguous():
        raise RuntimeError(
            "Payload tensor still has shared/non-zero-offset/noncontiguous storage after clone: "
            f"tensor_bytes={tensor_bytes} storage_bytes={storage_bytes} storage_offset={storage_offset} "
            f"is_contiguous={cloned.is_contiguous()}"
        )
    return cloned


def _human_eta(seconds: float | None) -> str:
    if seconds is None or not np.isfinite(seconds):
        return "unknown"
    seconds = int(max(0, round(seconds)))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h{minutes:02d}m{secs:02d}s"
    if minutes:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


def build_output_payload(
    *,
    record: CacheRecord,
    input_latents: torch.Tensor,
    context: torch.Tensor,
    caption: str,
) -> dict[str, Any]:
    dtype = input_latents.dtype if torch.is_tensor(input_latents) else torch.bfloat16
    return {
        "input_latents": _clone_tensor_for_payload(input_latents),
        "context": _clone_tensor_for_payload(context),
        "caption": caption,
        "caption_path": str(record.caption_path),
        "video_id": record.video_id,
        "clip_name": record.video_id,
        "source_cache_path": str(record.video_path),
        "source_cache_keys": ["raw_sbs_video", "caption"],
        "stereo_strength": torch.tensor(0.0, dtype=dtype),
        "cache_schema": "wan21_fused_stereo_latent_caption_cache_v1",
        "latent_layout": "fused_1024x512_from_raw_sbs_video",
        "latent_num_frames": int(input_latents.shape[1]),
        "source_width": 1024,
        "source_height": 512,
    }


def _encode_video_latents_batch(builder: WanVideoCacheBuilder, video_tensors: list[torch.Tensor]) -> torch.Tensor:
    if not video_tensors:
        raise ValueError("video_tensors must not be empty")
    builder.pipe.load_models_to_device(["vae"])
    video_batch = torch.stack(video_tensors, dim=0)
    latents = builder.pipe.vae.encode(video_batch, device=builder.device, tiled=False)
    return latents.to(dtype=builder.pipe.torch_dtype).cpu()


def _encode_contexts_batch(builder: WanVideoCacheBuilder, captions: list[str]) -> torch.Tensor:
    if not captions:
        raise ValueError("captions must not be empty")
    builder.pipe.load_models_to_device(["text_encoder"])
    contexts = builder.pipe.prompter.encode_prompt(captions, positive=None, device=builder.device)
    return contexts.to(dtype=builder.pipe.torch_dtype).cpu()


def _process_records(
    *,
    args: argparse.Namespace,
    builder: WanVideoCacheBuilder,
    batch_records: list[CacheRecord],
    output_dir: Path,
) -> tuple[int, list[dict[str, str]]]:
    prepared: list[tuple[CacheRecord, torch.Tensor]] = []
    captions: list[str] = []
    for record in batch_records:
        stereo_video, _fps = _read_video(
            record.video_path,
            num_threads=args.video_num_threads,
            width=args.expected_width,
            height=args.expected_height,
            max_frames=args.max_frames,
        )
        fused_video = _make_fused_1024x512_video(stereo_video)
        if fused_video.shape[1:3] != (args.expected_height, args.expected_width):
            raise ValueError(
                f"Expected fused video {args.expected_width}x{args.expected_height}, "
                f"got {fused_video.shape[2]}x{fused_video.shape[1]}"
            )
        video_tensor = _normalize_video(fused_video).to(dtype=builder.pipe.torch_dtype)
        prepared.append((record, video_tensor))
        caption = _read_text(record.caption_path)
        if not caption:
            raise ValueError(f"Caption is empty: {record.caption_path}")
        captions.append(caption)

    contexts = _encode_contexts_batch(builder, captions)
    input_latents_batch = _encode_video_latents_batch(builder, [video_tensor for _, video_tensor in prepared])

    processed = 0
    failures: list[dict[str, str]] = []
    for (record, _video_tensor), caption, context, input_latents in zip(prepared, captions, contexts, input_latents_batch):
        try:
            output_path = output_dir / f"{record.video_id}.pth"
            payload = build_output_payload(record=record, input_latents=input_latents, context=context, caption=caption)
            _atomic_torch_save(payload, output_path)
            processed += 1
        except Exception as exc:
            failures.append(
                {
                    "video_id": record.video_id,
                    "video_path": str(record.video_path),
                    "caption_path": str(record.caption_path),
                    "error": str(exc),
                }
            )
    return processed, failures


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    video_suffixes = tuple(suffix.strip() for suffix in args.video_suffixes.split(",") if suffix.strip())

    if args.records_jsonl is not None:
        records = _load_records_jsonl(args.records_jsonl.resolve())
        if args.sample_offset < 0:
            raise ValueError(f"sample_offset must be non-negative, got {args.sample_offset}")
        records = records[args.sample_offset:]
        if args.max_clips is not None:
            if args.max_clips < 0:
                raise ValueError(f"max_clips must be non-negative, got {args.max_clips}")
            records = records[:args.max_clips]
    else:
        records = _load_records(
            video_dir=args.video_dir,
            caption_dir=args.caption_dir,
            caption_extension=args.caption_extension,
            video_suffixes=video_suffixes,
        )
        records = _apply_selection(
            records,
            video_ids_path=args.video_ids_path,
            shard_index=args.shard_index,
            num_shards=args.num_shards,
            sample_offset=args.sample_offset,
            max_clips=args.max_clips,
        )

    print(
        json.dumps(
            {
                "selected_records": len(records),
                "output_dir": str(output_dir),
                "shard_index": args.shard_index,
                "num_shards": args.num_shards,
                "device": args.device,
                "layout": args.layout,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    if records:
        print(
            json.dumps(
                {
                    "first_record": records[0].video_id,
                    "first_video_path": str(records[0].video_path),
                    "first_caption_path": str(records[0].caption_path),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )

    if args.dry_run:
        return

    local_model_root = _normalize_local_model_root(
        (args.local_model_root or _default_local_model_root(ucpe_root=args.ucpe_root, model_id=args.model_id)),
        args.model_id,
    )
    builder_start = time.time()
    builder = WanVideoCacheBuilder(
        ucpe_root=args.ucpe_root,
        local_model_root=local_model_root,
        model_id=args.model_id,
        device=args.device,
        pipeline_device="cpu" if args.cpu_offload else args.device,
    )
    if args.cpu_offload:
        builder.pipe.enable_cpu_offload()
    print(
        json.dumps(
            {
                "builder_ready_sec": round(time.time() - builder_start, 3),
                "device": args.device,
                "pipeline_device": builder.pipeline_device,
                "cpu_offload": bool(args.cpu_offload),
                "batch_size": args.batch_size,
                "max_frames": args.max_frames,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    start_time = time.time()
    processed = 0
    skipped_existing = 0
    failures: list[dict[str, str]] = []

    processed_index = 0
    for batch_records in _chunked(records, args.batch_size):
        pending_records: list[CacheRecord] = []
        last_video_id = batch_records[-1].video_id
        for record in batch_records:
            output_path = output_dir / f"{record.video_id}.pth"
            if output_path.exists() and not args.overwrite:
                skipped_existing += 1
            else:
                pending_records.append(record)

        if pending_records:
            try:
                batch_processed, batch_failures = _process_records(
                    args=args,
                    builder=builder,
                    batch_records=pending_records,
                    output_dir=output_dir,
                )
                processed += batch_processed
                failures.extend(batch_failures)
                if batch_failures and not args.continue_on_error:
                    break
            except Exception as exc:
                if len(pending_records) > 1 and args.continue_on_error:
                    for record in pending_records:
                        try:
                            single_processed, single_failures = _process_records(
                                args=args,
                                builder=builder,
                                batch_records=[record],
                                output_dir=output_dir,
                            )
                            processed += single_processed
                            failures.extend(single_failures)
                        except Exception as single_exc:
                            failures.append(
                                {
                                    "video_id": record.video_id,
                                    "video_path": str(record.video_path),
                                    "caption_path": str(record.caption_path),
                                    "error": str(single_exc),
                                }
                            )
                else:
                    failures.append(
                        {
                            "video_id": pending_records[0].video_id if pending_records else last_video_id,
                            "video_path": str(pending_records[0].video_path) if pending_records else "",
                            "caption_path": str(pending_records[0].caption_path) if pending_records else "",
                            "error": str(exc),
                        }
                    )
                    if not args.continue_on_error:
                        break

        processed_index += len(batch_records)
        completed = processed + skipped_existing + len(failures)
        should_report = (processed_index % max(1, args.progress_every) == 0) or (processed_index == len(records))
        if should_report:
            elapsed = max(time.time() - start_time, 1e-9)
            rate = completed / elapsed
            remaining = max(0, len(records) - processed_index)
            eta_seconds = (remaining / rate) if rate > 0 else None
            print(
                json.dumps(
                    {
                        "index": processed_index,
                        "selected_records": len(records),
                        "processed": processed,
                        "skipped_existing": skipped_existing,
                        "failed": len(failures),
                        "elapsed_sec": round(elapsed, 3),
                        "rate_clips_per_sec": round(rate, 6),
                        "eta_sec": None if eta_seconds is None else round(eta_seconds, 3),
                        "eta_human": _human_eta(eta_seconds),
                        "last_video_id": last_video_id,
                        "batch_size": args.batch_size,
                        "max_frames": args.max_frames,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )

    elapsed = max(time.time() - start_time, 1e-9)
    completed = processed + skipped_existing + len(failures)
    summary = {
        "selected_records": len(records),
        "processed": processed,
        "skipped_existing": skipped_existing,
        "failed": len(failures),
        "output_dir": str(output_dir),
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
        "device": args.device,
        "elapsed_sec": round(elapsed, 3),
        "rate_clips_per_sec": round(completed / elapsed, 6),
    }
    if args.summary_json is not None:
        _atomic_write_json(summary, args.summary_json.resolve())
    if args.failure_json is not None:
        _atomic_write_json(failures, args.failure_json.resolve())
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)

    if failures and not args.continue_on_error:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
