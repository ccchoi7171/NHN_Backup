from __future__ import annotations

import random
import subprocess
import sys
import types
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional, Sequence

import torch
from PIL import Image


REPO_LOCAL_WAN_BUNDLE_RELATIVE = Path("models") / "Wan-AI" / "Wan2.1-T2V-1.3B"


def ensure_imageio_stub() -> None:
    """Allow CLI/help/import flows to survive when optional imageio isn't installed."""
    if "imageio" in sys.modules:
        return
    try:
        import imageio as _imageio  # type: ignore  # noqa: F401
    except ModuleNotFoundError:
        imageio_stub = types.ModuleType("imageio")

        def _imageio_missing(*args, **kwargs):
            raise ModuleNotFoundError(
                "imageio is required for stock imageio-based code paths, "
                "but this outpaint entrypoint uses ffmpeg helpers instead."
            )

        imageio_stub.get_reader = _imageio_missing  # type: ignore[attr-defined]
        imageio_stub.get_writer = _imageio_missing  # type: ignore[attr-defined]
        imageio_v3_stub = types.ModuleType("imageio.v3")
        imageio_v3_stub.immeta = _imageio_missing  # type: ignore[attr-defined]
        imageio_v3_stub.imread = _imageio_missing  # type: ignore[attr-defined]
        imageio_stub.v3 = imageio_v3_stub  # type: ignore[attr-defined]
        sys.modules["imageio"] = imageio_stub
        sys.modules["imageio.v3"] = imageio_v3_stub


def resolve_repo_local_wan_bundle(diffsynth_root: Path) -> Optional[Path]:
    bundle = diffsynth_root / REPO_LOCAL_WAN_BUNDLE_RELATIVE
    required = [
        bundle / "diffusion_pytorch_model.safetensors",
        bundle / "models_t5_umt5-xxl-enc-bf16.pth",
        bundle / "Wan2.1_VAE.pth",
        bundle / "google" / "umt5-xxl" / "tokenizer.json",
    ]
    return bundle if all(path.exists() for path in required) else None


def build_repo_local_wan_model_configs(model_config_cls: Any, diffsynth_root: Path) -> list[Any]:
    bundle = resolve_repo_local_wan_bundle(diffsynth_root)
    if bundle is None:
        return []
    return [
        model_config_cls(path=str(bundle / "diffusion_pytorch_model.safetensors")),
        model_config_cls(path=str(bundle / "models_t5_umt5-xxl-enc-bf16.pth")),
        model_config_cls(path=str(bundle / "Wan2.1_VAE.pth")),
    ]


def build_repo_local_wan_tokenizer_config(model_config_cls: Any, diffsynth_root: Path) -> Optional[Any]:
    bundle = resolve_repo_local_wan_bundle(diffsynth_root)
    if bundle is None:
        return None
    return model_config_cls(path=str(bundle / "google" / "umt5-xxl"))


def repo_local_wan_model_paths(diffsynth_root: Path) -> list[str]:
    bundle = resolve_repo_local_wan_bundle(diffsynth_root)
    if bundle is None:
        return []
    return [
        str(bundle / "diffusion_pytorch_model.safetensors"),
        str(bundle / "models_t5_umt5-xxl-enc-bf16.pth"),
        str(bundle / "Wan2.1_VAE.pth"),
    ]


def repo_local_wan_tokenizer_path(diffsynth_root: Path) -> Optional[str]:
    bundle = resolve_repo_local_wan_bundle(diffsynth_root)
    if bundle is None:
        return None
    return str(bundle / "google" / "umt5-xxl")


def resolve_wan_model_configs(
    model_config_cls: Any,
    *,
    explicit_paths: Sequence[str],
    diffsynth_root: Path,
    model_id: str,
) -> list[Any]:
    if explicit_paths:
        return [model_config_cls(path=path) for path in explicit_paths]
    local_configs = build_repo_local_wan_model_configs(model_config_cls, diffsynth_root)
    if local_configs:
        return local_configs
    return [
        model_config_cls(model_id=model_id, origin_file_pattern="diffusion_pytorch_model*.safetensors"),
        model_config_cls(model_id=model_id, origin_file_pattern="models_t5_umt5-xxl-enc-bf16.pth"),
        model_config_cls(model_id=model_id, origin_file_pattern="Wan2.1_VAE.pth"),
    ]


def resolve_wan_tokenizer_config(
    model_config_cls: Any,
    *,
    explicit_path: Optional[str],
    diffsynth_root: Path,
    model_id: str,
) -> Any:
    if explicit_path:
        return model_config_cls(path=explicit_path)
    local_config = build_repo_local_wan_tokenizer_config(model_config_cls, diffsynth_root)
    if local_config is not None:
        return local_config
    return model_config_cls(model_id=model_id, origin_file_pattern="google/umt5-xxl/")


def parse_torch_dtype(value: str, device: str) -> torch.dtype:
    value = value.lower()
    if value == "auto":
        return torch.bfloat16 if str(device).startswith(("cuda", "npu")) else torch.float32
    mapping = {
        "fp32": torch.float32,
        "float32": torch.float32,
        "fp16": torch.float16,
        "float16": torch.float16,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
    }
    if value not in mapping:
        raise ValueError(f"Unsupported torch dtype: {value}")
    return mapping[value]


@dataclass
class VideoProbe:
    width: int
    height: int
    num_frames: int
    fps: float
    duration: float


@dataclass(frozen=True)
class TemporalSamplingPlan:
    source_fps: float
    target_fps: float
    num_frames: int
    frame_count: int
    duration: float
    sampled_start_time: float
    sampled_end_time: float
    sampled_indices: tuple[int, ...]

    @property
    def clip_start(self) -> int:
        return int(self.sampled_indices[0])

    @property
    def index_diffs(self) -> tuple[int, ...]:
        if len(self.sampled_indices) < 2:
            return ()
        return tuple(
            int(self.sampled_indices[index + 1] - self.sampled_indices[index])
            for index in range(len(self.sampled_indices) - 1)
        )

    def index_diff_histogram(self) -> dict[int, int]:
        counter = Counter(int(value) for value in self.index_diffs)
        return dict(sorted(counter.items()))

    def to_summary_dict(self) -> dict[str, Any]:
        indices = list(self.sampled_indices)
        return {
            "source_fps": float(self.source_fps),
            "target_fps": float(self.target_fps),
            "frame_count": int(self.frame_count),
            "duration": float(self.duration),
            "sampled_start_time": float(self.sampled_start_time),
            "sampled_end_time": float(self.sampled_end_time),
            "sampled_indices": indices,
            "sampled_indices_head": indices[:10],
            "sampled_indices_tail": indices[-10:],
            "index_diff_histogram": {str(key): int(value) for key, value in self.index_diff_histogram().items()},
        }


@dataclass
class DecodedClip:
    frames: list[Image.Image]
    probe: VideoProbe
    clip_start: int
    temporal_plan: TemporalSamplingPlan


class TemporalSamplingError(RuntimeError):
    """Raised when a source video cannot support the requested temporal sampling plan."""


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def parse_fraction(value: str) -> float:
    value = value.strip()
    if "/" in value:
        num, den = value.split("/", 1)
        den = den or "1"
        den_value = float(den)
        if den_value == 0:
            return 0.0
        return float(num) / den_value
    return float(value)


@lru_cache(maxsize=4096)
def _probe_video_cached(video_path_str: str) -> tuple[int, int, int, float, float]:
    video_path = Path(video_path_str)
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-count_frames",
        "-show_entries",
        "stream=width,height,nb_read_frames,nb_frames,avg_frame_rate,r_frame_rate,duration",
        "-of",
        "json",
        str(video_path),
    ]
    result = subprocess.run(cmd, check=True, capture_output=True, text=True)
    import json

    payload = json.loads(result.stdout)
    streams = payload.get("streams", [])
    if not streams:
        raise RuntimeError(f"No video stream found: {video_path}")
    stream = streams[0]
    width = int(stream["width"])
    height = int(stream["height"])
    num_frames_raw = stream.get("nb_read_frames") or stream.get("nb_frames")
    if num_frames_raw not in (None, "N/A"):
        num_frames = int(float(num_frames_raw))
    else:
        duration = float(stream.get("duration") or 0.0)
        fps = parse_fraction(stream.get("avg_frame_rate") or stream.get("r_frame_rate") or "0/1")
        num_frames = int(round(duration * fps))
    if num_frames <= 0:
        raise RuntimeError(f"Could not determine frame count for {video_path}")
    fps = parse_fraction(stream.get("avg_frame_rate") or stream.get("r_frame_rate") or "0/1")
    fps = fps if fps > 0 else 16.0
    duration = float(stream.get("duration") or 0.0)
    if duration <= 0.0:
        duration = float(num_frames / fps)
    return width, height, num_frames, fps, duration


def probe_video(video_path: Path) -> VideoProbe:
    width, height, num_frames, fps, duration = _probe_video_cached(str(video_path.resolve()))
    return VideoProbe(width=width, height=height, num_frames=num_frames, fps=fps, duration=duration)


def build_temporal_sampling_plan(
    probe: VideoProbe,
    *,
    num_frames: int,
    target_fps: float,
    rng: Optional[random.Random] = None,
    start_time: Optional[float] = None,
) -> TemporalSamplingPlan:
    if num_frames <= 0:
        raise TemporalSamplingError(f"num_frames must be positive, got {num_frames}.")
    if target_fps <= 0:
        raise TemporalSamplingError(f"target_fps must be positive, got {target_fps}.")
    if probe.fps < target_fps:
        raise TemporalSamplingError(
            f"source_fps={probe.fps:.6f} is lower than target_fps={target_fps:.6f}; default behavior is skip/resample."
        )
    sample_span = float((num_frames - 1) / target_fps)
    max_start_time = float(((probe.num_frames - 1) / probe.fps) - sample_span)
    if max_start_time < 0:
        raise TemporalSamplingError(
            f"Video duration {probe.duration:.6f}s / frame_count={probe.num_frames} cannot support "
            f"{num_frames} frames at {target_fps:.6f}fps without padding."
        )

    if start_time is None:
        rng = rng or random.Random()
        sampled_start_time = float(rng.uniform(0.0, max_start_time))
    else:
        sampled_start_time = float(start_time)
        if sampled_start_time < 0.0 or sampled_start_time > max_start_time:
            raise TemporalSamplingError(
                f"start_time={sampled_start_time:.6f}s is outside the valid range [0, {max_start_time:.6f}] for "
                f"{num_frames}@{target_fps:.6f}fps."
            )

    sampled_end_time = float(sampled_start_time + sample_span)
    indices = tuple(int(round((sampled_start_time + (index / target_fps)) * probe.fps)) for index in range(num_frames))
    if len(indices) != num_frames:
        raise TemporalSamplingError(f"Expected {num_frames} indices, got {len(indices)}.")
    if indices[0] < 0 or indices[-1] >= probe.num_frames:
        raise TemporalSamplingError(
            f"Sampled indices exceed bounds: first={indices[0]}, last={indices[-1]}, frame_count={probe.num_frames}."
        )
    if any(indices[index + 1] <= indices[index] for index in range(len(indices) - 1)):
        raise TemporalSamplingError(
            "Timestamp-based mapping produced duplicate/non-increasing frame indices. "
            "Default behavior is skip/resample instead of padding or reuse."
        )

    return TemporalSamplingPlan(
        source_fps=float(probe.fps),
        target_fps=float(target_fps),
        num_frames=int(num_frames),
        frame_count=int(probe.num_frames),
        duration=float(probe.duration),
        sampled_start_time=sampled_start_time,
        sampled_end_time=sampled_end_time,
        sampled_indices=indices,
    )


def decode_indexed_clip(
    video_path: Path,
    *,
    frame_indices: Sequence[int],
    probe: Optional[VideoProbe] = None,
    temporal_plan: Optional[TemporalSamplingPlan] = None,
) -> DecodedClip:
    probe = probe or probe_video(video_path)
    if not frame_indices:
        raise ValueError("frame_indices must not be empty.")
    indices = [int(index) for index in frame_indices]
    if indices != sorted(indices):
        raise ValueError(f"frame_indices must be sorted in ascending order, got {indices[:8]}...")
    if len(set(indices)) != len(indices):
        raise ValueError("frame_indices must be unique.")
    if indices[0] < 0 or indices[-1] >= probe.num_frames:
        raise ValueError(
            f"Requested indexed clip [{indices[0]}, ..., {indices[-1]}] exceeds total frames {probe.num_frames}."
        )
    select_expr = "+".join(f"eq(n\\,{index})" for index in indices)
    vf = f"select='{select_expr}'"
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(video_path),
        "-vf",
        vf,
        "-vsync",
        "0",
        "-an",
        "-sn",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert process.stdout is not None
    frame_bytes = int(probe.width * probe.height * 3)
    frames: list[Image.Image] = []
    try:
        for _ in range(len(indices)):
            raw = process.stdout.read(frame_bytes)
            if len(raw) < frame_bytes:
                break
            frames.append(Image.frombytes("RGB", (probe.width, probe.height), raw))
    finally:
        stderr = process.stderr.read().decode("utf-8", errors="ignore") if process.stderr is not None else ""
        return_code = process.wait()
    if return_code != 0:
        raise RuntimeError(f"ffmpeg indexed decode failed for {video_path}: {stderr}")
    if len(frames) != len(indices):
        raise RuntimeError(
            f"Decoded {len(frames)} frames, expected {len(indices)}. video={video_path}, "
            f"indices_head={indices[:5]}, indices_tail={indices[-5:]}"
        )
    if temporal_plan is None:
        temporal_plan = TemporalSamplingPlan(
            source_fps=float(probe.fps),
            target_fps=float(probe.fps),
            num_frames=int(len(indices)),
            frame_count=int(probe.num_frames),
            duration=float(probe.duration),
            sampled_start_time=float(indices[0] / probe.fps),
            sampled_end_time=float(indices[-1] / probe.fps),
            sampled_indices=tuple(indices),
        )
    return DecodedClip(frames=frames, probe=probe, clip_start=int(indices[0]), temporal_plan=temporal_plan)


def decode_temporal_sampled_clip(
    video_path: Path,
    *,
    num_frames: int,
    target_fps: float,
    probe: Optional[VideoProbe] = None,
    rng: Optional[random.Random] = None,
    start_time: Optional[float] = None,
) -> DecodedClip:
    probe = probe or probe_video(video_path)
    plan = build_temporal_sampling_plan(
        probe,
        num_frames=num_frames,
        target_fps=target_fps,
        rng=rng,
        start_time=start_time,
    )
    return decode_indexed_clip(
        video_path,
        frame_indices=plan.sampled_indices,
        probe=probe,
        temporal_plan=plan,
    )


def decode_contiguous_clip(
    video_path: Path,
    *,
    start_frame: int,
    num_frames: int,
    probe: Optional[VideoProbe] = None,
) -> DecodedClip:
    probe = probe or probe_video(video_path)
    if start_frame < 0 or start_frame + num_frames > probe.num_frames:
        raise ValueError(
            f"Requested clip [{start_frame}, {start_frame + num_frames}) exceeds total frames {probe.num_frames}."
        )
    vf = f"select='between(n\\,{start_frame}\\,{start_frame + num_frames - 1})'"
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(video_path),
        "-vf",
        vf,
        "-vsync",
        "0",
        "-an",
        "-sn",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert process.stdout is not None
    frame_bytes = int(probe.width * probe.height * 3)
    frames: list[Image.Image] = []
    try:
        for _ in range(num_frames):
            raw = process.stdout.read(frame_bytes)
            if len(raw) < frame_bytes:
                break
            frames.append(Image.frombytes("RGB", (probe.width, probe.height), raw))
    finally:
        stderr = process.stderr.read().decode("utf-8", errors="ignore") if process.stderr is not None else ""
        return_code = process.wait()
    if return_code != 0:
        raise RuntimeError(f"ffmpeg decode failed for {video_path}: {stderr}")
    if len(frames) != num_frames:
        raise RuntimeError(
            f"Decoded {len(frames)} frames, expected {num_frames}. video={video_path}, start={start_frame}"
        )
    temporal_plan = TemporalSamplingPlan(
        source_fps=float(probe.fps),
        target_fps=float(probe.fps),
        num_frames=int(num_frames),
        frame_count=int(probe.num_frames),
        duration=float(probe.duration),
        sampled_start_time=float(start_frame / probe.fps),
        sampled_end_time=float((start_frame + num_frames - 1) / probe.fps),
        sampled_indices=tuple(range(int(start_frame), int(start_frame + num_frames))),
    )
    return DecodedClip(frames=frames, probe=probe, clip_start=start_frame, temporal_plan=temporal_plan)


def tensor_frame_to_pil(frame: torch.Tensor) -> Image.Image:
    frame = frame.detach().cpu().clamp(-1.0, 1.0)
    frame = ((frame + 1.0) * 127.5).round().to(torch.uint8)
    frame = frame.permute(1, 2, 0).contiguous().numpy()
    return Image.fromarray(frame)
