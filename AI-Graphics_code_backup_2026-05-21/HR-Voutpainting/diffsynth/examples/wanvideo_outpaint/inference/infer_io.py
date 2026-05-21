from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Sequence

from PIL import Image

from examples.wanvideo_outpaint.common_runtime import ensure_dir


def crop_video_for_export(
    frames: Sequence[Image.Image],
    *,
    top: int,
    bottom: int,
    left: int,
    right: int,
) -> List[Image.Image]:
    if not frames:
        raise ValueError("No frames to crop.")
    width, height = frames[0].size
    crop_box = (int(left), int(top), int(width - right), int(height - bottom))
    if crop_box[0] < 0 or crop_box[1] < 0 or crop_box[2] <= crop_box[0] or crop_box[3] <= crop_box[1]:
        raise ValueError(
            f"Invalid export crop box {crop_box} for frame size {(height, width)}."
        )
    return [frame.crop(crop_box) for frame in frames]


def save_video_ffmpeg(frames: Sequence[Image.Image], output_path: Path, fps: float) -> None:
    if not frames:
        raise ValueError("No frames to save.")
    width, height = frames[0].size
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(float(fps)),
        "-i",
        "pipe:0",
        "-an",
        "-vcodec",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(output_path),
    ]
    process = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert process.stdin is not None
    try:
        for frame in frames:
            process.stdin.write(frame.convert("RGB").tobytes())
        process.stdin.close()
        stderr = process.stderr.read().decode("utf-8", errors="ignore") if process.stderr is not None else ""
        return_code = process.wait()
    finally:
        if process.stdin and not process.stdin.closed:
            process.stdin.close()
    if return_code != 0:
        raise RuntimeError(f"ffmpeg video save failed: {stderr}")


def write_round_debug(round_dir: Path, current_video: Sequence[Image.Image], round_meta: Dict[str, Any]) -> None:
    ensure_dir(round_dir)
    for frame_id, frame in enumerate(current_video[: min(8, len(current_video))]):
        frame.save(round_dir / f"preview_{frame_id:04d}.png")
    (round_dir / "round_meta.json").write_text(
        json.dumps(round_meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def write_infer_summary(
    summary_path: Path,
    *,
    source_video: Path,
    clip_start: int,
    temporal_plan: Any,
    num_frames: int,
    source_probe: Any,
    rounds: List[Dict[str, Any]],
    output_path: Path,
    output_fps: float,
    world_size: int,
    tile_batch_size: int,
    skip_empty_tiles: bool,
    internal_canvas_size_hw: List[int],
    export_size_hw: List[int],
    export_crop_rule: Dict[str, int],
    saved_output_size_hw: List[int],
    checkpoint_info: Dict[str, Any] | None = None,
) -> None:
    summary = {
        "source_video": str(source_video.resolve()),
        "clip_start": int(clip_start),
        "num_frames": int(num_frames),
        "source_probe": {
            "width": int(source_probe.width),
            "height": int(source_probe.height),
            "num_frames": int(source_probe.num_frames),
            "fps": float(source_probe.fps),
            "duration": float(source_probe.duration),
        },
        "temporal_plan": temporal_plan.to_summary_dict(),
        "rounds": rounds,
        "output_path": str(output_path.resolve()),
        "output_fps": output_fps,
        "world_size": int(world_size),
        "tile_batch_size_per_device": int(tile_batch_size),
        "effective_parallel_tiles": int(tile_batch_size * world_size),
        "skip_empty_tiles": bool(skip_empty_tiles),
        "skip_empty_tiles_guidance": (
            "Canonical production default keeps empty tiles. "
            "If skip_empty_tiles is enabled for smoke runs, verify that later rounds do not need those empty tiles."
        ),
        "internal_canvas_size_hw": [int(internal_canvas_size_hw[0]), int(internal_canvas_size_hw[1])],
        "export_size_hw": [int(export_size_hw[0]), int(export_size_hw[1])],
        "export_crop_rule": {
            "top": int(export_crop_rule["top"]),
            "bottom": int(export_crop_rule["bottom"]),
            "left": int(export_crop_rule["left"]),
            "right": int(export_crop_rule["right"]),
        },
        "saved_output_size_hw": [int(saved_output_size_hw[0]), int(saved_output_size_hw[1])],
    }
    if checkpoint_info is not None:
        summary["checkpoint"] = checkpoint_info
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
