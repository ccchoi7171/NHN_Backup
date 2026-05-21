from __future__ import annotations

import csv
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

THIS_FILE = Path(__file__).resolve()
DIFFSYNTH_ROOT = THIS_FILE.parents[3]
if str(DIFFSYNTH_ROOT) not in sys.path:
    sys.path.insert(0, str(DIFFSYNTH_ROOT))

import torch

from examples.wanvideo_outpaint.common_runtime import (
    decode_contiguous_clip,
    ensure_dir,
    probe_video,
    tensor_frame_to_pil,
    TemporalSamplingError,
)


@dataclass
class TrainingBatch:
    batch: Dict[str, Any]
    first_sample: Dict[str, Any]
    first_latent_summary: Dict[str, Any]
def read_csv_rows(metadata_path: Path) -> List[Dict[str, Any]]:
    with metadata_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows = [dict(row) for row in reader]
    if not rows:
        raise ValueError(f"CSV is empty: {metadata_path}")
    return rows


def resolve_video_path(base_path: Optional[Path], value: str) -> Path:
    path = Path(value)
    if path.is_absolute() or base_path is None:
        return path
    return (base_path / path).resolve()


def save_tensor_video_frames(video: torch.Tensor, folder: Path, limit: Optional[int] = None) -> None:
    ensure_dir(folder)
    num_frames = int(video.shape[1])
    if limit is not None:
        num_frames = min(num_frames, int(limit))
    for frame_id in range(num_frames):
        image = tensor_frame_to_pil(video[:, frame_id])
        image.save(folder / f"{frame_id:04d}.png")


def save_mask_summary(mask_tokens: torch.Tensor) -> Dict[str, Any]:
    total = int(mask_tokens.numel())
    known = float(mask_tokens.sum().item())
    return {
        "known_token_sum": known,
        "token_count": total,
        "known_ratio": 0.0 if total == 0 else known / total,
    }


def to_jsonable(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): to_jsonable(subvalue) for key, subvalue in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    return value


def dump_first_sample_debug(batch: TrainingBatch, dump_dir: Path) -> None:
    ensure_dir(dump_dir)
    sample = batch.first_sample
    save_tensor_video_frames(sample["target_video"], dump_dir / "target_video")
    save_tensor_video_frames(sample["anchor_video"], dump_dir / "anchor_video")
    save_tensor_video_frames(sample["condition_video"], dump_dir / "condition_video")
    save_tensor_video_frames(sample["condition_mask_video"].repeat(3, 1, 1, 1), dump_dir / "condition_mask_video")

    (dump_dir / "relative_position.json").write_text(
        json.dumps(sample["relative_position"].tolist(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    meta = sample.get("sample_meta", {})
    debug_meta = {
        "clip_start": meta.get("clip_start"),
        "num_frames": meta.get("num_frames"),
        "sample_seed": meta.get("sample_seed"),
        "sample_index": meta.get("sample_index"),
        "original_size_hw": meta.get("original_size_hw"),
        "source_size_before_working_pad_hw": meta.get("source_size_before_working_pad_hw"),
        "final_working_size_hw": meta.get("final_working_size_hw"),
        "internal_canvas_size_hw": meta.get("internal_canvas_size_hw"),
        "export_size_hw": meta.get("export_size_hw"),
        "export_crop_rule": meta.get("export_crop_rule"),
        "tile_size_hw": meta.get("tile_size_hw"),
        "working_pad": meta.get("working_pad"),
        "working_pad_mode": meta.get("working_pad_mode"),
        "working_transform": meta.get("working_transform"),
        "target_window_working": meta.get("target_window_working"),
        "anchor_window_working": meta.get("anchor_window_working"),
        "overlap_window_working": meta.get("overlap_window_working"),
        "alignment_note": meta.get("alignment_note"),
        "relative_position_mode": meta.get("relative_position_mode"),
        "anchor_policy": meta.get("anchor_policy"),
        "dynamic_anchor_size": meta.get("dynamic_anchor_size"),
        "anchor_size": meta.get("anchor_size"),
        "anchor_size_range_hw": meta.get("anchor_size_range_hw"),
        "overlap_ratio": meta.get("overlap_ratio"),
        "overlap_ratio_range_hw": meta.get("overlap_ratio_range_hw"),
        "geometry_authority": meta.get("geometry_authority"),
        "source_video_path": meta.get("source_video_path"),
        "source_clip_start": meta.get("source_clip_start"),
        "source_num_frames": meta.get("source_num_frames"),
        "source_fps": meta.get("source_fps"),
    }
    (dump_dir / "sample_meta.json").write_text(
        json.dumps(to_jsonable(debug_meta), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (dump_dir / "latent_summary.json").write_text(
        json.dumps(to_jsonable(batch.first_latent_summary), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def sample_rows_with_replacement(rows: Sequence[Mapping[str, Any]], batch_size: int, rng: random.Random) -> List[Dict[str, Any]]:
    return [dict(rows[rng.randrange(len(rows))]) for _ in range(batch_size)]


def build_manual_training_batch(
    pipe: WanVideoOutpaintPipeline,
    rows: Sequence[Mapping[str, Any]],
    *,
    dataset_base_path: Optional[Path],
    base_sample_seed: int,
    target_fps: float,
    sample_seeds: Optional[Sequence[int]] = None,
    sample_indices: Optional[Sequence[int]] = None,
    timing_recorder: Optional[Callable[[str, float], None]] = None,
) -> TrainingBatch:
    _ = timing_recorder
    _ = target_fps
    samples: List[Dict[str, Any]] = []
    prompts: List[str] = []
    shared_anchor_size = pipe.sample_builder.sample_anchor_size(random.Random(base_sample_seed))

    for sample_offset, row in enumerate(rows):
        normalized = pipe.normalize_csv_row_aliases(row)
        video_path = resolve_video_path(dataset_base_path, str(normalized["video"]))
        probe = probe_video(video_path)
        if probe.num_frames < int(pipe.num_frames):
            raise TemporalSamplingError(
                f"Video {video_path} has frame_count={int(probe.num_frames)} < required num_frames={int(pipe.num_frames)}."
            )

        sample_seed = int(sample_seeds[sample_offset]) if sample_seeds is not None else int(base_sample_seed + sample_offset)
        sample_index = int(sample_indices[sample_offset]) if sample_indices is not None else int(sample_seed)
        temporal_rng = random.Random(sample_seed)
        max_start_frame = int(probe.num_frames - pipe.num_frames)
        start_frame = temporal_rng.randrange(max_start_frame + 1) if max_start_frame > 0 else 0
        decoded = decode_contiguous_clip(
            video_path,
            start_frame=start_frame,
            num_frames=pipe.num_frames,
            probe=probe,
        )

        sample = pipe.sample_builder.build(
            decoded.frames,
            sample_seed=sample_seed,
            sample_index=sample_index,
            original_size=(probe.height, probe.width),
            anchor_size_override=shared_anchor_size,
        )
        sample_meta = dict(sample["sample_meta"])
        sample_meta.update(
            {
                "source_video_path": str(video_path),
                "source_clip_start": int(decoded.clip_start),
                "source_num_frames": int(probe.num_frames),
                "source_fps": float(probe.fps),
                "source_duration_sec": float(probe.duration),
                "sampled_start_time": float(decoded.temporal_plan.sampled_start_time),
                "sampled_end_time": float(decoded.temporal_plan.sampled_end_time),
                "sampled_indices_head": list(decoded.temporal_plan.sampled_indices[:10]),
                "sampled_indices_tail": list(decoded.temporal_plan.sampled_indices[-10:]),
            }
        )
        sample["sample_meta"] = sample_meta
        prompts.append(str(normalized["prompt"]))
        samples.append(sample)

    target_video = torch.stack([sample["target_video"] for sample in samples], dim=0)
    anchor_video = torch.stack([sample["anchor_video"] for sample in samples], dim=0)
    condition_video = torch.stack([sample["condition_video"] for sample in samples], dim=0)
    condition_mask_video = torch.stack([sample["condition_mask_video"] for sample in samples], dim=0)
    loss_mask_video = torch.stack([sample["loss_mask_video"] for sample in samples], dim=0)
    relative_position = torch.stack([sample["relative_position"] for sample in samples], dim=0)

    latent_outputs = pipe.condition_builder.build(
        target_video=target_video,
        condition_video=condition_video,
        condition_mask_video=condition_mask_video,
    )
    context = pipe.encode_prompt(prompts)
    first_latent_summary = {
        "input_latents_shape": list(latent_outputs["input_latents"][0].shape),
        "condition_latents_shape": list(latent_outputs["condition_latents"][0].shape),
        "condition_mask_latents_shape": list(latent_outputs["condition_mask_latents"][0].shape),
        "unknown_mask_latents_shape": list(latent_outputs["unknown_mask_latents"][0].shape),
        "condition_mask_tokens_shape": list(latent_outputs["condition_mask_tokens"][0].shape),
        **save_mask_summary(latent_outputs["condition_mask_tokens"][0]),
    }

    payload = {
        "target_video": target_video,
        "anchor_video": anchor_video,
        "condition_video": condition_video,
        "condition_mask_video": condition_mask_video,
        "loss_mask_video": loss_mask_video,
        "relative_position": relative_position,
        "sample_meta": [sample["sample_meta"] for sample in samples],
        "context": context,
        # layout_encoder / rre_encoder는 trainable module이므로 Accelerate가 소유하는
        # OutpaintTrainModule.forward 내부에서만 실행되도록 둔다.
        # compute_training_loss()가 anchor_video + relative_position으로 layout_dit_input을 자동 구성한다.
        **latent_outputs,
    }
    return TrainingBatch(batch=payload, first_sample=samples[0], first_latent_summary=first_latent_summary)
