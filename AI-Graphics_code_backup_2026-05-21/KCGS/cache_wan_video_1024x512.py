#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch
import torch.nn.functional as F


VIDEO_PATH_KEYS = (
    "video_path",
    "video",
    "file",
    "filename",
    "filepath",
    "stereo_video",
)
CAPTION_TEXT_KEYS = ("caption", "prompt", "text")
CAPTION_PATH_KEYS = ("caption_path", "text_path", "prompt_path")
VIDEO_ID_KEYS = ("video_id", "id", "name")
DEFAULT_VIDEO_SUFFIXES = (".mp4", ".webm", ".mov", ".mkv", ".avi")


@dataclass(frozen=True)
class CacheRecord:
    video_id: str
    video_path: Path
    caption: str


def _candidate_existing_paths(paths: Sequence[Path | None]) -> list[Path]:
    out: list[Path] = []
    for path in paths:
        if path is None:
            continue
        resolved = path.expanduser().resolve()
        if resolved.exists() and resolved not in out:
            out.append(resolved)
    return out


def _default_ucpe_root() -> Path:
    repo_root = Path(__file__).resolve().parent
    ai_graphics_root = repo_root.parents[2]
    env_root = os.environ.get("UCPE_ROOT")
    candidates = _candidate_existing_paths(
        [
            Path(env_root) if env_root else None,
            repo_root.parent / "UCPE_VR180",
            ai_graphics_root / "Stereoscopic/repos/HR-Voutpainting/UCPE",
            ai_graphics_root / "backup_staging/UCPE_VR180_BACKUP_20260520/repo_snapshot/UCPE_VR180",
        ]
    )
    if candidates:
        return candidates[0]
    return (repo_root.parent / "UCPE_VR180").resolve()


def _model_exists_under_root(local_model_root: Path, model_id: str) -> bool:
    root = _normalize_local_model_root(local_model_root, model_id)
    owner, model_name = model_id.split("/", 1) if "/" in model_id else ("", model_id)
    candidates = [root / model_id]
    if owner:
        candidates.append(root / owner / model_name)
    return any(candidate.exists() for candidate in candidates)


def _default_local_model_root(*, ucpe_root: Path, model_id: str) -> Path:
    ai_graphics_root = Path(__file__).resolve().parent.parents[2]
    env_root = os.environ.get("WAN_LOCAL_MODEL_ROOT") or os.environ.get("LOCAL_MODEL_ROOT")
    raw_candidates = [
        Path(env_root) if env_root else None,
        ucpe_root / "models",
        ai_graphics_root / "models",
        ai_graphics_root / "Stereoscopic/repos/HR-Voutpainting/models",
        ai_graphics_root / "Stereoscopic/repos/diffsynth_wan_VR180/models",
    ]
    for candidate in _candidate_existing_paths(raw_candidates):
        if _model_exists_under_root(candidate, model_id):
            return _normalize_local_model_root(candidate, model_id)
    return _normalize_local_model_root((ucpe_root / "models"), model_id)


def _normalize_local_model_root(local_model_root: Path, model_id: str) -> Path:
    local_model_root = local_model_root.resolve()
    owner, model_name = model_id.split("/", 1) if "/" in model_id else ("", model_id)

    if (local_model_root / model_id).exists():
        return local_model_root
    if owner and (local_model_root / owner / model_name).exists():
        return local_model_root
    if local_model_root.name == model_name and owner and local_model_root.parent.name == owner:
        return local_model_root.parent.parent
    if owner and local_model_root.name == owner and (local_model_root / model_name).exists():
        return local_model_root.parent
    return local_model_root


def _first_nonempty(mapping: dict[str, Any], keys: Sequence[str]) -> str | None:
    for key in keys:
        value = mapping.get(key)
        if value is None:
            continue
        value = str(value).strip()
        if value:
            return value
    return None


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip()


def _candidate_roots(*roots: Path | None) -> list[Path]:
    out: list[Path] = []
    for root in roots:
        if root is None:
            continue
        if root not in out:
            out.append(root)
    return out


def _resolve_path_like(
    path_like: str,
    *,
    candidate_roots: Sequence[Path],
    allowed_suffixes: Sequence[str] | None = None,
) -> Path:
    raw = Path(path_like)
    candidates: list[Path] = []
    if raw.is_absolute():
        candidates.append(raw)
    else:
        candidates.extend(root / raw for root in candidate_roots)

    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()

    if raw.suffix or not allowed_suffixes:
        tried = "\n- ".join(str(path) for path in candidates)
        raise FileNotFoundError(f"Could not resolve path `{path_like}`. Tried:\n- {tried}")

    suffixed_candidates: list[Path] = []
    for candidate in candidates:
        for suffix in allowed_suffixes:
            suffixed = candidate.with_suffix(suffix)
            suffixed_candidates.append(suffixed)
            if suffixed.exists():
                return suffixed.resolve()

    tried = "\n- ".join(str(path) for path in suffixed_candidates)
    raise FileNotFoundError(f"Could not resolve path stem `{path_like}` with suffixes {allowed_suffixes}. Tried:\n- {tried}")


def _load_json_like(path: Path) -> list[dict[str, Any]]:
    if path.suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            payload = payload.get("samples", [])
        if not isinstance(payload, list):
            raise ValueError(f"Expected list-like JSON payload in {path}")
        return list(payload)

    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def _load_manifest_records(
    manifest_path: Path,
    *,
    video_root: Path | None,
    caption_root: Path | None,
    video_suffixes: Sequence[str],
    caption_extension: str,
) -> list[CacheRecord]:
    manifest_path = manifest_path.resolve()
    manifest_parent = manifest_path.parent
    roots_for_video = _candidate_roots(video_root, manifest_parent)
    roots_for_caption = _candidate_roots(caption_root, manifest_parent)

    raw_records: list[dict[str, Any]]
    if manifest_path.suffix == ".csv":
        with manifest_path.open("r", newline="", encoding="utf-8") as handle:
            raw_records = list(csv.DictReader(handle))
    elif manifest_path.suffix in {".json", ".jsonl"}:
        raw_records = _load_json_like(manifest_path)
    else:
        raise ValueError(f"Unsupported manifest format: {manifest_path.suffix}")

    records: list[CacheRecord] = []
    for idx, row in enumerate(raw_records):
        video_like = _first_nonempty(row, VIDEO_PATH_KEYS)
        if video_like is None:
            raise ValueError(f"Manifest row {idx} has no video path field. Supported keys: {VIDEO_PATH_KEYS}")

        video_path = _resolve_path_like(
            video_like,
            candidate_roots=roots_for_video,
            allowed_suffixes=video_suffixes,
        )

        caption_text = _first_nonempty(row, CAPTION_TEXT_KEYS)
        if caption_text is None:
            caption_like = _first_nonempty(row, CAPTION_PATH_KEYS)
            if caption_like is None:
                raise ValueError(
                    f"Manifest row {idx} has no caption text/path field. "
                    f"Supported text keys: {CAPTION_TEXT_KEYS}, path keys: {CAPTION_PATH_KEYS}"
                )
            caption_path = _resolve_path_like(
                caption_like,
                candidate_roots=roots_for_caption,
                allowed_suffixes=(caption_extension,),
            )
            caption_text = _read_text(caption_path)

        video_id = _first_nonempty(row, VIDEO_ID_KEYS) or video_path.stem
        records.append(CacheRecord(video_id=video_id, video_path=video_path, caption=caption_text))

    return records


def _load_directory_records(
    video_dir: Path,
    caption_dir: Path,
    *,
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
                caption=_read_text(caption_path),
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
    shard_index: int | None,
    num_shards: int | None,
    sample_offset: int | None,
    max_samples: int | None,
) -> list[CacheRecord]:
    if video_ids_path is not None:
        allowed = _read_video_ids_file(video_ids_path.resolve())
        records = [record for record in records if record.video_id in allowed]

    if num_shards is not None:
        if num_shards <= 0:
            raise ValueError(f"num_shards must be positive, got {num_shards}")
        if shard_index is None:
            raise ValueError("shard_index must be provided when num_shards is set")
        if not (0 <= shard_index < num_shards):
            raise ValueError(f"shard_index must be in [0, {num_shards - 1}], got {shard_index}")
        records = [record for idx, record in enumerate(records) if idx % num_shards == shard_index]

    if sample_offset is not None:
        if sample_offset < 0:
            raise ValueError(f"sample_offset must be non-negative, got {sample_offset}")
        records = records[sample_offset:]

    if max_samples is not None:
        if max_samples < 0:
            raise ValueError(f"max_samples must be non-negative, got {max_samples}")
        records = records[:max_samples]

    return records


def _read_video(path: Path, *, num_threads: int = 1) -> tuple[np.ndarray, float]:
    try:
        from decord import VideoReader, cpu

        vr = VideoReader(str(path), ctx=cpu(0), num_threads=max(1, int(num_threads)))
        video = vr.get_batch(range(len(vr))).asnumpy()
        fps = float(vr.get_avg_fps())
        return video, fps
    except Exception:
        import imageio.v2 as imageio

        reader = imageio.get_reader(str(path), format="ffmpeg")
        meta = reader.get_meta_data()
        fps = float(meta.get("fps", 0.0) or 0.0)
        frames = [frame for frame in reader]
        reader.close()
        if not frames:
            raise RuntimeError(f"Video file has no decodable frames: {path}")
        return np.stack(frames, axis=0), fps


def _resize_video(video: np.ndarray, *, width: int, height: int) -> np.ndarray:
    video_tensor = torch.from_numpy(video).permute(0, 3, 1, 2).float()
    video_tensor = F.interpolate(
        video_tensor,
        size=(height, width),
        mode="bilinear",
        align_corners=False,
        antialias=True,
    )
    video_tensor = video_tensor.round().clamp(0, 255).to(torch.uint8)
    return video_tensor.permute(0, 2, 3, 1).cpu().numpy()


def _normalize_video(video: np.ndarray) -> torch.Tensor:
    video = video.astype(np.float32)
    video = video / 255.0 * 2.0 - 1.0
    return torch.from_numpy(video).permute(3, 0, 1, 2).contiguous()


class WanVideoCacheBuilder:
    def __init__(
        self,
        *,
        ucpe_root: Path,
        local_model_root: Path,
        model_id: str,
        device: str,
        pipeline_device: str | None = None,
    ):
        ucpe_root = ucpe_root.resolve()
        if not ucpe_root.exists():
            raise FileNotFoundError(f"UCPE root does not exist: {ucpe_root}")
        if str(ucpe_root) not in sys.path:
            sys.path.insert(0, str(ucpe_root))

        from diffsynth.pipelines.wan_video_panshot import ModelConfig, WanVideoPipeline

        self.device = device
        self.pipeline_device = pipeline_device or "cpu"
        self.pipe = WanVideoPipeline.from_pretrained(
            torch_dtype=torch.bfloat16,
            device=self.pipeline_device,
            model_configs=[
                ModelConfig(
                    model_id=model_id,
                    origin_file_pattern="models_t5_umt5-xxl-enc-bf16.pth",
                    local_model_path=str(local_model_root),
                ),
                ModelConfig(
                    model_id=model_id,
                    origin_file_pattern="Wan2.1_VAE.pth",
                    local_model_path=str(local_model_root),
                ),
            ],
            tokenizer_config=ModelConfig(
                model_id=model_id,
                origin_file_pattern="google/*",
                local_model_path=str(local_model_root),
            ),
        )
        self.pipe.device = device

    @torch.inference_mode()
    def encode_context(self, text: str) -> torch.Tensor:
        self.pipe.load_models_to_device(["text_encoder"])
        context = self.pipe.prompter.encode_prompt(text, positive=None, device=self.device)
        return context[0].to(dtype=self.pipe.torch_dtype).cpu()

    @torch.inference_mode()
    def encode_video_latents(self, video: torch.Tensor) -> torch.Tensor:
        self.pipe.load_models_to_device(["vae"])
        latents = self.pipe.vae.encode(video.unsqueeze(0), device=self.device, tiled=False)
        return latents[0].to(dtype=self.pipe.torch_dtype).cpu()


def _build_payload(
    *,
    record: CacheRecord,
    input_latents: torch.Tensor,
    context: torch.Tensor,
    fps: float,
    source_num_frames: int,
    expected_width: int,
    expected_height: int,
    emit_compat_stereo_keys: bool,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "input_latents": input_latents.contiguous(),
        "context": context.contiguous(),
        "caption": record.caption,
        "video_id": record.video_id,
        "source_video_path": str(record.video_path),
        "fps": float(fps),
        "num_frames": int(source_num_frames),
        "latent_num_frames": int(input_latents.shape[1]),
        "source_width": expected_width,
        "source_height": expected_height,
        "stereo_strength": torch.tensor(0.0, dtype=input_latents.dtype),
        "cache_schema": "wan21_video_caption_fused_cache_v1",
        "latent_layout": "full_1024x512_video",
        "compat_left_right_from_full_latent": bool(emit_compat_stereo_keys),
    }

    if emit_compat_stereo_keys:
        latent_width = int(input_latents.shape[-1])
        if latent_width % 2 != 0:
            raise ValueError(f"Expected even latent width for compatibility split, got {latent_width}")
        half = latent_width // 2
        payload["left_input_latents"] = input_latents[..., :half].contiguous()
        payload["right_input_latents"] = input_latents[..., half:].contiguous()

    return payload


def _atomic_torch_save(payload: dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + f".tmp.{os.getpid()}")
    torch.save(payload, tmp_path)
    tmp_path.replace(output_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Cache 1024x512 video clips and captions into Wan2.1-compatible .pth files. "
            "Outputs full input_latents/context and can also emit compatibility left/right keys "
            "so the new files can coexist with existing stereo cache files."
        )
    )
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--manifest", type=Path, help="CSV/JSON/JSONL manifest describing video/caption pairs.")
    input_group.add_argument("--video-dir", type=Path, help="Directory containing video files to scan recursively.")

    parser.add_argument("--caption-dir", type=Path, help="Caption directory when using --video-dir.")
    parser.add_argument("--video-root", type=Path, default=None, help="Base root for relative video paths in the manifest.")
    parser.add_argument("--caption-root", type=Path, default=None, help="Base root for relative caption paths in the manifest.")
    parser.add_argument("--caption-extension", type=str, default=".txt", help="Caption file extension for directory/manifest stem resolution.")
    parser.add_argument("--video-suffixes", type=str, default=",".join(DEFAULT_VIDEO_SUFFIXES), help="Comma-separated video suffixes to scan or resolve.")

    parser.add_argument("--output-dir", type=Path, required=True, help="Directory where .pth cache files will be written.")
    parser.add_argument("--video-ids-path", type=Path, default=None, help="Optional newline-separated video_id allowlist.")
    parser.add_argument("--shard-index", type=int, default=None, help="Shard index for manual multi-process parallelism.")
    parser.add_argument("--num-shards", type=int, default=None, help="Total number of shards for manual multi-process parallelism.")
    parser.add_argument("--sample-offset", type=int, default=None, help="Skip the first N selected samples.")
    parser.add_argument("--max-samples", type=int, default=None, help="Process at most N selected samples.")

    parser.add_argument("--expected-width", type=int, default=1024, help="Expected input video width.")
    parser.add_argument("--expected-height", type=int, default=512, help="Expected input video height.")
    parser.add_argument("--expected-frames", type=int, default=161, help="Expected frame count. Use 0 to disable.")
    parser.add_argument(
        "--resize-if-needed",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="If true, resize mismatched videos to expected width/height instead of failing.",
    )
    parser.add_argument("--video-num-threads", type=int, default=4, help="Decode threads per process for decord/imageio.")

    parser.add_argument("--ucpe-root", type=Path, default=_default_ucpe_root(), help="UCPE_VR180 repo root used for Wan pipeline imports.")
    parser.add_argument(
        "--local-model-root",
        type=Path,
        default=None,
        help="Root containing ./<model_id>/... local model files. Defaults to <ucpe-root>/models.",
    )
    parser.add_argument("--model-id", type=str, default="Wan-AI/Wan2.1-T2V-1.3B", help="Wan model id.")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Torch device for encoding.")

    parser.add_argument(
        "--emit-compat-stereo-keys",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Emit left_input_latents/right_input_latents by splitting the fused latent width in half. "
            "Keep this enabled if you want the new cache files to coexist with old stereo-cache loaders."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Overwrite existing output .pth files. Default is to skip existing files.",
    )
    parser.add_argument(
        "--continue-on-error",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Continue processing later records even if one record fails.",
    )
    parser.add_argument(
        "--dry-run",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Only resolve and print the selected records without loading Wan models or writing cache files.",
    )
    return parser.parse_args()


def _load_records(args: argparse.Namespace) -> list[CacheRecord]:
    video_suffixes = tuple(suffix.strip() for suffix in args.video_suffixes.split(",") if suffix.strip())
    if args.manifest is not None:
        return _load_manifest_records(
            args.manifest,
            video_root=args.video_root,
            caption_root=args.caption_root,
            video_suffixes=video_suffixes,
            caption_extension=args.caption_extension,
        )

    if args.caption_dir is None:
        raise ValueError("--caption-dir is required when using --video-dir")

    return _load_directory_records(
        args.video_dir,
        args.caption_dir,
        caption_extension=args.caption_extension,
        video_suffixes=video_suffixes,
    )


def main() -> None:
    args = parse_args()
    local_model_root = _normalize_local_model_root(
        (args.local_model_root or _default_local_model_root(ucpe_root=args.ucpe_root, model_id=args.model_id)),
        args.model_id,
    )
    records = _load_records(args)
    records = _apply_selection(
        records,
        video_ids_path=args.video_ids_path,
        shard_index=args.shard_index,
        num_shards=args.num_shards,
        sample_offset=args.sample_offset,
        max_samples=args.max_samples,
    )

    print(f"[cache_wan_video_1024x512] selected_records={len(records)} output_dir={args.output_dir}")
    if records:
        print(f"[cache_wan_video_1024x512] first_record={records[0].video_id} -> {records[0].video_path}")

    if args.dry_run:
        return

    builder = WanVideoCacheBuilder(
        ucpe_root=args.ucpe_root,
        local_model_root=local_model_root,
        model_id=args.model_id,
        device=args.device,
    )

    processed = 0
    skipped = 0
    failures: list[tuple[str, str]] = []

    for index, record in enumerate(records, start=1):
        output_path = args.output_dir / f"{record.video_id}.pth"
        if output_path.exists() and not args.overwrite:
            skipped += 1
            print(f"[{index}/{len(records)}] skip existing: {output_path.name}")
            continue

        try:
            video, fps = _read_video(record.video_path, num_threads=args.video_num_threads)
            frames, height, width, channels = video.shape
            if channels != 3:
                raise ValueError(f"Expected RGB video with 3 channels, got shape {tuple(video.shape)}")

            if (width, height) != (args.expected_width, args.expected_height):
                if args.resize_if_needed:
                    video = _resize_video(video, width=args.expected_width, height=args.expected_height)
                    frames, height, width, channels = video.shape
                else:
                    raise ValueError(
                        f"Expected {args.expected_width}x{args.expected_height}, got {width}x{height}. "
                        f"Use --resize-if-needed if you want automatic resizing."
                    )

            if args.expected_frames > 0 and frames != args.expected_frames:
                raise ValueError(
                    f"Expected {args.expected_frames} frames for mixed-cache compatibility, got {frames} frames."
                )

            video_tensor = _normalize_video(video)
            context = builder.encode_context(record.caption)
            input_latents = builder.encode_video_latents(video_tensor)
            payload = _build_payload(
                record=record,
                input_latents=input_latents,
                context=context,
                fps=fps,
                source_num_frames=frames,
                expected_width=width,
                expected_height=height,
                emit_compat_stereo_keys=args.emit_compat_stereo_keys,
            )
            _atomic_torch_save(payload, output_path)
            processed += 1
            print(
                f"[{index}/{len(records)}] saved {output_path.name} "
                f"latents={tuple(input_latents.shape)} context={tuple(context.shape)} fps={fps:.3f}"
            )
        except Exception as exc:
            failures.append((record.video_id, str(exc)))
            print(f"[{index}/{len(records)}] failed {record.video_id}: {exc}", file=sys.stderr)
            if not args.continue_on_error:
                break

    print(
        f"[cache_wan_video_1024x512] done processed={processed} skipped={skipped} failed={len(failures)} "
        f"output_dir={args.output_dir}"
    )
    if failures:
        for video_id, message in failures[:20]:
            print(f"  - {video_id}: {message}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
