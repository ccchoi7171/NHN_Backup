from __future__ import annotations

"""Wan outpaint sample을 canonical working-canvas 경로 기준으로 시각화하는 툴.

이 스크립트는 현재 train seam과 동일한 샘플 가공 흐름을 사람 눈으로 확인하기 위해 만든다.
실제 출력은 다음 과정을 모두 보여준다.

1. raw temporal clip
2. shorter-side resize 후 pre-crop clip
3. sample_size center-crop 후 internal working clip
4. overlap coverage 때문에 추가 resize가 일어났다면, 최종 working clip
5. 최종 working clip에서의 dynamic anchor / canonical target tile / overlap
6. target / anchor / overlap / condition mask / condition video / loss mask
7. relative_position / sample_meta JSON

중요
----
- 이 툴은 현재 `OutpaintSampleBuilder`의 핵심 로직을 standalone으로 mirror 한다.
- 즉 예전 direct-crop inspector가 아니라, 최신 centered working-canvas sample builder와 같은 전처리 흐름을 보여준다.
- 해상도는 파일명과 패널 라벨에 모두 포함한다.
"""

import argparse
import csv
import importlib
import json
import math
import random
import subprocess
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from tqdm import tqdm

from examples.wanvideo_outpaint.common_cli import load_geometry_module

THIS_FILE = Path(__file__).resolve()
REPO_ROOT = THIS_FILE.parents[4]
DIFFSYNTH_ROOT = REPO_ROOT / "diffsynth"
DEFAULT_METADATA_PATH = REPO_ROOT / "dataset" / "train.csv"
if str(DIFFSYNTH_ROOT) not in sys.path:
    sys.path.insert(0, str(DIFFSYNTH_ROOT))

GEOMETRY_MODULE = load_geometry_module(
    DIFFSYNTH_ROOT,
    module_name="hrvo_wan_video_outpaint_geometry_inspector",
)
CANONICAL_GEOMETRY = GEOMETRY_MODULE.DEFAULT_OUTPAINT_GEOMETRY
GEOMETRY_AUTHORITY_PATH = GEOMETRY_MODULE.GEOMETRY_AUTHORITY_PATH


_PRODUCTION_SAMPLER_SYMBOLS: Optional[Tuple[Any, Any]] = None
PRODUCTION_GEOMETRY_AUTHORITY = GEOMETRY_AUTHORITY_PATH


def _install_package_stub(name: str, path: Path) -> None:
    if name in sys.modules:
        return
    module = types.ModuleType(name)
    module.__path__ = [str(path)]
    sys.modules[name] = module


def _bootstrap_outpaint_module_for_tools():
    package_root = DIFFSYNTH_ROOT / "diffsynth"
    _install_package_stub("diffsynth", package_root)
    _install_package_stub("diffsynth.core", package_root / "core")
    _install_package_stub("diffsynth.core.device", package_root / "core" / "device")
    _install_package_stub("diffsynth.diffusion", package_root / "diffusion")
    _install_package_stub("diffsynth.models", package_root / "models")
    _install_package_stub("diffsynth.pipelines", package_root / "pipelines")

    if "diffsynth.core.device.npu_compatible_device" not in sys.modules:
        npu_mod = types.ModuleType("diffsynth.core.device.npu_compatible_device")
        npu_mod.get_device_type = lambda: "cpu"
        sys.modules[npu_mod.__name__] = npu_mod

    if "diffsynth.core.gradient" not in sys.modules:
        gradient_mod = types.ModuleType("diffsynth.core.gradient")
        gradient_mod.gradient_checkpoint_forward = (
            lambda model, use_gradient_checkpointing, use_gradient_checkpointing_offload, *args, **kwargs: model(*args, **kwargs)
        )
        sys.modules[gradient_mod.__name__] = gradient_mod

    if "diffsynth.diffusion.base_pipeline" not in sys.modules:
        base_pipeline_mod = types.ModuleType("diffsynth.diffusion.base_pipeline")

        class BasePipeline:
            def __init__(self, *, device="cpu", torch_dtype=torch.float32, **kwargs):
                self.device = torch.device(device)
                self.torch_dtype = torch_dtype
                for key, value in kwargs.items():
                    setattr(self, key, value)

            def generate_noise(self, shape, *, seed, rand_device="cpu", device=None, torch_dtype=None):
                generator = torch.Generator(device=rand_device)
                generator.manual_seed(int(seed))
                return torch.randn(shape, generator=generator, device=device or self.device, dtype=torch_dtype or self.torch_dtype)

        base_pipeline_mod.BasePipeline = BasePipeline
        sys.modules[base_pipeline_mod.__name__] = base_pipeline_mod

    if "diffsynth.diffusion.flow_match" not in sys.modules:
        flow_match_mod = types.ModuleType("diffsynth.diffusion.flow_match")

        class FlowMatchScheduler:
            num_train_timesteps = 4

            def __init__(self, *_args, **_kwargs):
                self.timesteps = torch.linspace(1.0, 0.25, steps=self.num_train_timesteps, dtype=torch.float32)
                self.linear_timesteps_weights = torch.ones_like(self.timesteps)

            def set_timesteps(self, num_inference_steps, training=False, denoising_strength=1.0, shift=1.0):
                _ = (training, denoising_strength, shift)
                steps = max(1, int(num_inference_steps))
                self.timesteps = torch.linspace(1.0, 0.25, steps=steps, dtype=torch.float32)
                self.linear_timesteps_weights = torch.ones_like(self.timesteps)

            def add_noise(self, latents, noise, timestep):
                return latents + noise * float(timestep.reshape(-1)[0].item())

            def training_weight(self, timestep):
                return torch.ones_like(timestep, dtype=torch.float32)

            def training_target(self, input_latents, noise, timestep):
                _ = timestep
                return noise

            def step(self, noise_pred, timestep, current_latents):
                _ = timestep
                return current_latents - 0.1 * noise_pred

        flow_match_mod.FlowMatchScheduler = FlowMatchScheduler
        sys.modules[flow_match_mod.__name__] = flow_match_mod

    if "diffsynth.models.wan_video_dit" not in sys.modules:
        wan_dit_mod = types.ModuleType("diffsynth.models.wan_video_dit")

        class WanModel(torch.nn.Module):
            def __init__(self, *args, **kwargs):
                super().__init__()

        def sinusoidal_embedding_1d(dim: int, position: torch.Tensor) -> torch.Tensor:
            if dim % 2 != 0:
                raise ValueError(f"sinusoidal_embedding_1d expects even dim, got {dim}")
            position = position.to(torch.float32)
            half = dim // 2
            frequencies = torch.pow(torch.tensor(10000.0), -torch.arange(half, dtype=torch.float32) / max(half, 1))
            angles = torch.outer(position.reshape(-1), frequencies)
            return torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1)

        wan_dit_mod.WanModel = WanModel
        wan_dit_mod.sinusoidal_embedding_1d = sinusoidal_embedding_1d
        sys.modules[wan_dit_mod.__name__] = wan_dit_mod

    return importlib.import_module("diffsynth.pipelines.wan_video_outpaint")


def _load_production_sampler_symbols() -> Tuple[Any, Any]:
    global _PRODUCTION_SAMPLER_SYMBOLS
    if _PRODUCTION_SAMPLER_SYMBOLS is None:
        try:
            module = importlib.import_module("diffsynth.pipelines.wan_video_outpaint")
        except ModuleNotFoundError:
            module = _bootstrap_outpaint_module_for_tools()
        _PRODUCTION_SAMPLER_SYMBOLS = (module.OutpaintSampleBuilder, module.WindowRect)
    return _PRODUCTION_SAMPLER_SYMBOLS


# ---------------------------
# basic structures
# ---------------------------


@dataclass(frozen=True)
class VideoProbe:
    width: int
    height: int
    num_frames: int
    fps: float


@dataclass(frozen=True)
class DecodedClip:
    frames: List[Image.Image]
    probe: VideoProbe
    clip_start: int


@dataclass(frozen=True)
class WindowRect:
    top: int
    left: int
    height: int
    width: int

    @property
    def bottom(self) -> int:
        return self.top + self.height

    @property
    def right(self) -> int:
        return self.left + self.width

    def intersect(self, other: "WindowRect") -> Optional["WindowRect"]:
        top = max(self.top, other.top)
        left = max(self.left, other.left)
        bottom = min(self.bottom, other.bottom)
        right = min(self.right, other.right)
        if bottom <= top or right <= left:
            return None
        return WindowRect(top=top, left=left, height=bottom - top, width=right - left)

    def is_full_cover_of(self, other: "WindowRect") -> bool:
        return (
            self.top == other.top
            and self.left == other.left
            and self.height == other.height
            and self.width == other.width
        )

    def to_dict(self) -> Dict[str, int]:
        return {
            "top": int(self.top),
            "left": int(self.left),
            "height": int(self.height),
            "width": int(self.width),
            "bottom": int(self.bottom),
            "right": int(self.right),
        }


# ---------------------------
# csv / ffprobe / ffmpeg
# ---------------------------


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def read_csv_rows(metadata_path: Path) -> List[Dict[str, Any]]:
    with metadata_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows = [dict(row) for row in reader]
    if not rows:
        raise ValueError(f"CSV is empty: {metadata_path}")
    return rows


def normalize_csv_row_aliases(row: Mapping[str, Any]) -> Dict[str, Any]:
    video_value = row.get("video") if "video" in row else row.get("video_path")
    prompt_value = row.get("prompt") if "prompt" in row else row.get("caption")
    if video_value is None:
        raise KeyError("CSV row must contain `video` or `video_path`.")
    if prompt_value is None:
        raise KeyError("CSV row must contain `prompt` or `caption`.")
    normalized = dict(row)
    normalized["video"] = video_value
    normalized["prompt"] = prompt_value
    return normalized


def resolve_video_path(base_path: Optional[Path], value: str) -> Path:
    path = Path(value)
    if path.is_absolute() or base_path is None:
        return path
    return (base_path / path).resolve()


def _parse_fraction(value: str) -> float:
    if value in (None, "", "0/0"):
        return 0.0
    if "/" in value:
        num, den = value.split("/", 1)
        den_value = float(den)
        return 0.0 if den_value == 0 else float(num) / den_value
    return float(value)


def probe_video(video_path: Path) -> VideoProbe:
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
    payload = json.loads(result.stdout)
    streams = payload.get("streams", [])
    if not streams:
        raise RuntimeError(f"ffprobe returned no video stream for {video_path}")
    stream = streams[0]
    width = int(stream["width"])
    height = int(stream["height"])
    fps = _parse_fraction(stream.get("avg_frame_rate") or stream.get("r_frame_rate") or "0/1")
    num_frames_raw = stream.get("nb_read_frames") or stream.get("nb_frames")
    if num_frames_raw not in (None, "N/A"):
        num_frames = int(float(num_frames_raw))
    else:
        duration = float(stream.get("duration") or 0.0)
        num_frames = int(round(duration * fps))
    if num_frames <= 0:
        raise RuntimeError(f"Could not determine frame count for {video_path}")
    return VideoProbe(width=width, height=height, num_frames=num_frames, fps=fps if fps > 0 else 16.0)


def decode_contiguous_clip(video_path: Path, *, start_frame: int, num_frames: int, probe: Optional[VideoProbe] = None) -> DecodedClip:
    probe = probe or probe_video(video_path)
    if start_frame < 0:
        raise ValueError("start_frame must be >= 0")
    if start_frame + num_frames > probe.num_frames:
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
    frame_bytes = probe.width * probe.height * 3
    frames: List[Image.Image] = []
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
    return DecodedClip(frames=frames, probe=probe, clip_start=start_frame)


def save_video_ffmpeg(frames: Sequence[Image.Image], output_path: Path, fps: float) -> None:
    if not frames:
        raise ValueError("No frames to save.")
    ensure_dir(output_path.parent)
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


# ---------------------------
# tensor / geometry helpers
# ---------------------------


def _round_down_to_multiple(value: int, divisor: int) -> int:
    return (value // divisor) * divisor


def _round_up_to_multiple(value: int, divisor: int) -> int:
    return int(math.ceil(value / divisor) * divisor)


def format_hw(height: int, width: int) -> str:
    return f"{int(height)}x{int(width)}"


def image_to_tensor(image: Image.Image) -> torch.Tensor:
    tensor = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
    tensor = tensor.view(image.size[1], image.size[0], len(image.getbands())).to(torch.float32)
    tensor = tensor / 127.5 - 1.0
    return tensor.permute(2, 0, 1).contiguous()


def frames_to_video_tensor(frames: Sequence[Image.Image]) -> torch.Tensor:
    frame_tensors = [image_to_tensor(frame.convert("RGB")) for frame in frames]
    return torch.stack(frame_tensors, dim=1).contiguous()


def tensor_frame_to_pil(frame: torch.Tensor) -> Image.Image:
    frame = frame.detach().cpu().clamp(-1.0, 1.0)
    frame = ((frame + 1.0) * 127.5).round().to(torch.uint8)
    frame = frame.permute(1, 2, 0).contiguous().numpy()
    return Image.fromarray(frame)


def mask_frame_to_pil(mask_frame: torch.Tensor) -> Image.Image:
    mask_frame = mask_frame.detach().cpu().clamp(0.0, 1.0)
    mask_uint8 = (mask_frame * 255.0).round().to(torch.uint8)
    if mask_uint8.ndim == 3 and mask_uint8.shape[0] == 1:
        mask_uint8 = mask_uint8.repeat(3, 1, 1)
    if mask_uint8.ndim == 2:
        mask_uint8 = mask_uint8.unsqueeze(0).repeat(3, 1, 1)
    image = mask_uint8.permute(1, 2, 0).contiguous().numpy()
    return Image.fromarray(image)


def _resize_video_spatial(video: torch.Tensor, size: Tuple[int, int], mode: str = "bilinear") -> torch.Tensor:
    c, t, _, _ = video.shape
    frames = video.permute(1, 0, 2, 3).contiguous()
    frames = F.interpolate(
        frames,
        size=size,
        mode=mode,
        align_corners=False if mode in ("bilinear", "bicubic") else None,
    )
    return frames.permute(1, 0, 2, 3).contiguous().view(c, t, size[0], size[1])


def _resize_shorter_side(video: torch.Tensor, shorter_side: int, mode: str = "bilinear") -> Tuple[torch.Tensor, float, Tuple[int, int]]:
    _, _, src_h, src_w = video.shape
    scale = float(shorter_side) / float(min(src_h, src_w))
    resized_h = max(1, int(round(src_h * scale)))
    resized_w = max(1, int(round(src_w * scale)))
    resized = _resize_video_spatial(video, (resized_h, resized_w), mode=mode)
    return resized, scale, (resized_h, resized_w)


def _center_crop_video(video: torch.Tensor, size: Tuple[int, int]) -> Tuple[torch.Tensor, WindowRect]:
    target_h, target_w = int(size[0]), int(size[1])
    _, _, src_h, src_w = video.shape
    if src_h < target_h or src_w < target_w:
        raise ValueError(f"Cannot center-crop {target_h}x{target_w} from resized frame {src_h}x{src_w}.")
    top = int((src_h - target_h) // 2)
    left = int((src_w - target_w) // 2)
    cropped = video[:, :, top:top + target_h, left:left + target_w].contiguous()
    return cropped, WindowRect(top=top, left=left, height=target_h, width=target_w)


def sample_temporal_clip(video: torch.Tensor, *, num_frames: int, rng: random.Random) -> Tuple[torch.Tensor, int]:
    total_frames = int(video.shape[1])
    if total_frames < num_frames:
        raise ValueError(
            f"Clip length {total_frames} is shorter than required num_frames={num_frames}. Current outpaint sampling does not pad."
        )
    if total_frames == num_frames:
        return video, 0
    clip_start = rng.randint(0, total_frames - num_frames)
    return video[:, clip_start: clip_start + num_frames], clip_start


def validate_rect(
    rect: WindowRect,
    *,
    working_h: int,
    working_w: int,
    alignment: int,
    expected_size: Optional[Tuple[int, int]] = None,
    name: str,
) -> None:
    if rect.top % alignment != 0 or rect.left % alignment != 0:
        raise ValueError(f"{name} top/left must stay aligned to the configured 16px grid.")
    if rect.top < 0 or rect.left < 0 or rect.bottom > working_h or rect.right > working_w:
        raise ValueError(f"{name} {rect} is out of bounds for working frame {working_h}x{working_w}.")
    if expected_size is not None and (rect.height != expected_size[0] or rect.width != expected_size[1]):
        raise ValueError(
            f"{name} must keep size {expected_size[0]}x{expected_size[1]}, got {rect.height}x{rect.width}."
        )


def crop_video(video: torch.Tensor, rect: WindowRect) -> torch.Tensor:
    return video[:, :, rect.top:rect.bottom, rect.left:rect.right].contiguous()


def prepare_working_clip(
    clip: torch.Tensor,
    *,
    working_height: int,
    working_width: int,
) -> Dict[str, Any]:
    original_h, original_w = int(clip.shape[-2]), int(clip.shape[-1])
    pre_crop_resized_clip, initial_resize_scale, pre_crop_resized_hw = _resize_shorter_side(clip, working_height)
    if pre_crop_resized_hw[0] < working_height or pre_crop_resized_hw[1] < working_width:
        fallback_scale = max(working_height / pre_crop_resized_hw[0], working_width / pre_crop_resized_hw[1])
        pre_crop_resized_hw = (
            max(working_height, int(math.ceil(pre_crop_resized_hw[0] * fallback_scale))),
            max(working_width, int(math.ceil(pre_crop_resized_hw[1] * fallback_scale))),
        )
        pre_crop_resized_clip = _resize_video_spatial(pre_crop_resized_clip, pre_crop_resized_hw)
        initial_resize_scale *= fallback_scale
    center_cropped_working_clip, crop_window = _center_crop_video(pre_crop_resized_clip, (working_height, working_width))
    return {
        "raw_temporal_clip": clip,
        "pre_crop_resized_clip": pre_crop_resized_clip,
        "center_cropped_working_clip": center_cropped_working_clip,
        "final_working_clip": center_cropped_working_clip,
        "original_size_hw": [int(original_h), int(original_w)],
        "pre_crop_resized_size_hw": [int(pre_crop_resized_hw[0]), int(pre_crop_resized_hw[1])],
        "final_working_size_hw": [int(working_height), int(working_width)],
        "initial_resize_scale": float(initial_resize_scale),
        "crop_offset": [int(crop_window.top), int(crop_window.left)],
        "coverage_resize_enabled": False,
    }


def sample_centered_anchor_target_rects(
    clip: torch.Tensor,
    rng: random.Random,
    *,
    target_height: int,
    target_width: int,
    alignment: int,
    max_trials: int,
    dynamic_anchor_size: bool,
    anchor_size_range: Tuple[int, int, int, int],
    overlap_ratio: Tuple[float, float, float, float],
    minimum_overlap_hw: Tuple[int, int],
    preprocess_meta: Dict[str, Any],
    anchor_size_override: Optional[Tuple[int, int]] = None,
) -> Tuple[torch.Tensor, WindowRect, WindowRect, Dict[str, Any]]:
    OutpaintSampleBuilder, ProductionWindowRect = _load_production_sampler_symbols()
    builder = OutpaintSampleBuilder(
        target_height=target_height,
        target_width=target_width,
        num_frames=int(clip.shape[1]),
        window_alignment=alignment,
        max_anchor_sampling_trials=max_trials,
        working_height=int(clip.shape[-2]),
        working_width=int(clip.shape[-1]),
        dynamic_anchor_size=dynamic_anchor_size,
        anchor_size=anchor_size_range,
        overlap_ratio=overlap_ratio,
        minimum_overlap_hw=minimum_overlap_hw,
        geometry_authority=PRODUCTION_GEOMETRY_AUTHORITY,
    )
    sampled_clip, target_rect, anchor_rect, trial_meta = builder._sample_centered_anchor_target_rects(
        clip,
        rng,
        anchor_size_override=anchor_size_override,
        preprocess_meta=preprocess_meta,
    )
    _ = ProductionWindowRect
    mirrored_target = WindowRect(top=target_rect.top, left=target_rect.left, height=target_rect.height, width=target_rect.width)
    mirrored_anchor = WindowRect(top=anchor_rect.top, left=anchor_rect.left, height=anchor_rect.height, width=anchor_rect.width)
    return sampled_clip, mirrored_target, mirrored_anchor, trial_meta


def sample_centered_anchor_target_trial(
    clip: torch.Tensor,
    rng: random.Random,
    *,
    target_height: int,
    target_width: int,
    alignment: int,
    dynamic_anchor_size: bool,
    anchor_size_range: Tuple[int, int, int, int],
    overlap_ratio: Tuple[float, float, float, float],
    minimum_overlap_hw: Tuple[int, int],
    preprocess_meta: Dict[str, Any],
    anchor_size_override: Optional[Tuple[int, int]] = None,
) -> Tuple[torch.Tensor, Optional[WindowRect], Optional[WindowRect], Dict[str, Any], Optional[str]]:
    OutpaintSampleBuilder, _ = _load_production_sampler_symbols()
    builder = OutpaintSampleBuilder(
        target_height=target_height,
        target_width=target_width,
        num_frames=int(clip.shape[1]),
        window_alignment=alignment,
        max_anchor_sampling_trials=1,
        working_height=int(clip.shape[-2]),
        working_width=int(clip.shape[-1]),
        dynamic_anchor_size=dynamic_anchor_size,
        anchor_size=anchor_size_range,
        overlap_ratio=overlap_ratio,
        minimum_overlap_hw=minimum_overlap_hw,
        geometry_authority=PRODUCTION_GEOMETRY_AUTHORITY,
    )
    sampled_clip, target_rect, anchor_rect, trial_meta, trial_error = builder._sample_centered_anchor_target_trial(
        clip,
        rng,
        anchor_size_override=anchor_size_override,
        preprocess_meta=preprocess_meta,
    )
    if target_rect is None or anchor_rect is None:
        return sampled_clip if sampled_clip is not None else clip, None, None, trial_meta, trial_error
    mirrored_target = WindowRect(top=target_rect.top, left=target_rect.left, height=target_rect.height, width=target_rect.width)
    mirrored_anchor = WindowRect(top=anchor_rect.top, left=anchor_rect.left, height=anchor_rect.height, width=anchor_rect.width)
    return sampled_clip if sampled_clip is not None else clip, mirrored_target, mirrored_anchor, trial_meta, trial_error


def build_sample(
    frames: Sequence[Image.Image],
    *,
    sample_seed: int,
    sample_index: int,
    num_frames: int,
    target_height: int,
    target_width: int,
    alignment: int,
    max_anchor_sampling_trials: int,
    working_height: int,
    working_width: int,
    dynamic_anchor_size: bool,
    anchor_size: Tuple[int, int, int, int],
    overlap_ratio: Tuple[float, float, float, float],
    minimum_overlap_hw: Tuple[int, int],
    original_size: Tuple[int, int],
    explicit_target_rect: Optional[WindowRect] = None,
    explicit_anchor_rect: Optional[WindowRect] = None,
    anchor_size_override: Optional[Tuple[int, int]] = None,
) -> Dict[str, Any]:
    rng = random.Random(sample_seed)
    video = frames_to_video_tensor(frames)
    raw_temporal_clip, internal_clip_start = sample_temporal_clip(video, num_frames=num_frames, rng=rng)

    prepared = prepare_working_clip(
        raw_temporal_clip,
        working_height=working_height,
        working_width=working_width,
    )
    center_cropped_working_clip = prepared["center_cropped_working_clip"]
    working_clip = prepared["center_cropped_working_clip"]
    preprocess_meta = dict(prepared)
    working_h, working_w = int(working_clip.shape[-2]), int(working_clip.shape[-1])

    if explicit_target_rect is not None or explicit_anchor_rect is not None:
        if explicit_target_rect is None or explicit_anchor_rect is None:
            raise ValueError("explicit_target_rect and explicit_anchor_rect must be provided together.")
        target_rect = explicit_target_rect
        anchor_rect = explicit_anchor_rect
        validate_rect(
            target_rect,
            working_h=working_h,
            working_w=working_w,
            alignment=alignment,
            expected_size=(target_height, target_width),
            name="target_window",
        )
        validate_rect(anchor_rect, working_h=working_h, working_w=working_w, alignment=alignment, name="anchor_window")
        preprocess_meta["sampling_mode"] = "explicit_rects_on_center_cropped_working_clip"
    else:
        working_clip, target_rect, anchor_rect, preprocess_meta = sample_centered_anchor_target_rects(
            working_clip,
            rng,
            target_height=target_height,
            target_width=target_width,
            alignment=alignment,
            max_trials=max_anchor_sampling_trials,
            dynamic_anchor_size=dynamic_anchor_size,
            anchor_size_range=anchor_size,
            overlap_ratio=overlap_ratio,
            minimum_overlap_hw=minimum_overlap_hw,
            preprocess_meta=preprocess_meta,
            anchor_size_override=anchor_size_override,
        )

    final_working_clip = working_clip
    final_working_h, final_working_w = int(final_working_clip.shape[-2]), int(final_working_clip.shape[-1])
    if final_working_h != working_height or final_working_w != working_width:
        raise AssertionError(
            f"Inspector working clip drifted from fixed sample_size: got {final_working_h}x{final_working_w}, expected {working_height}x{working_width}."
        )
    overlap = target_rect.intersect(anchor_rect)
    if overlap is None:
        raise ValueError("target/anchor overlap is empty. Outpaint sampling requires at least one known overlap region.")
    if overlap.is_full_cover_of(target_rect):
        raise ValueError("target/anchor overlap is full coverage. Outpaint sampling requires a non-trivial unknown region.")
    min_overlap_h, min_overlap_w = int(minimum_overlap_hw[0]), int(minimum_overlap_hw[1])
    if overlap.height < min_overlap_h or overlap.width < min_overlap_w:
        raise ValueError(
            "target/anchor overlap must satisfy the canonical minimum overlap per axis. "
            f"got {overlap.height}x{overlap.width}, required >= {min_overlap_h}x{min_overlap_w}."
        )

    target_video = crop_video(final_working_clip, target_rect)
    anchor_video = crop_video(final_working_clip, anchor_rect)
    overlap_video = crop_video(final_working_clip, overlap)

    condition_mask_frame = torch.zeros((1, target_height, target_width), dtype=torch.float32)
    local_top = overlap.top - target_rect.top
    local_left = overlap.left - target_rect.left
    condition_mask_frame[:, local_top: local_top + overlap.height, local_left: local_left + overlap.width] = 1.0
    condition_mask_video = condition_mask_frame.unsqueeze(1).repeat(1, final_working_clip.shape[1], 1, 1)
    condition_video = target_video * condition_mask_video
    loss_mask_video = 1.0 - condition_mask_video

    relative_position = [
        float(anchor_rect.top - target_rect.top),
        float(anchor_rect.left - target_rect.left),
        float(anchor_rect.height),
        float(anchor_rect.width),
        float(target_rect.height),
        float(target_rect.width),
    ]

    sample_meta = {
        "geometry_authority": PRODUCTION_GEOMETRY_AUTHORITY,
        "clip_start": int(internal_clip_start),
        "num_frames": int(final_working_clip.shape[1]),
        "sample_seed": int(sample_seed),
        "sample_index": int(sample_index),
        "original_size_hw": [int(original_size[0]), int(original_size[1])],
        "pre_crop_resized_size_hw": [int(preprocess_meta.get("pre_crop_resized_size_hw", [final_working_h, final_working_w])[0]), int(preprocess_meta.get("pre_crop_resized_size_hw", [final_working_h, final_working_w])[1])],
        "internal_canvas_size_hw": [int(CANONICAL_GEOMETRY.internal_canvas_size_hw[0]), int(CANONICAL_GEOMETRY.internal_canvas_size_hw[1])],
        "export_size_hw": [int(CANONICAL_GEOMETRY.export_size_hw[0]), int(CANONICAL_GEOMETRY.export_size_hw[1])],
        "export_crop_rule": {
            "top": int(CANONICAL_GEOMETRY.export_crop.top),
            "bottom": int(CANONICAL_GEOMETRY.export_crop.bottom),
            "left": int(CANONICAL_GEOMETRY.export_crop.left),
            "right": int(CANONICAL_GEOMETRY.export_crop.right),
        },
        "tile_size_hw": [int(CANONICAL_GEOMETRY.tile_size_hw[0]), int(CANONICAL_GEOMETRY.tile_size_hw[1])],
        "minimum_overlap_hw": [int(minimum_overlap_hw[0]), int(minimum_overlap_hw[1])],
        "final_working_size_hw": [int(final_working_h), int(final_working_w)],
        "initial_resize_scale": float(preprocess_meta.get("initial_resize_scale", 1.0)),
        "crop_offset": [int(preprocess_meta.get("crop_offset", [0, 0])[0]), int(preprocess_meta.get("crop_offset", [0, 0])[1])],
        "coverage_resize_enabled": False,
        "target_window_working": target_rect.to_dict(),
        "anchor_window_working": anchor_rect.to_dict(),
        "overlap_window_working": overlap.to_dict(),
        "alignment_note": "16px alignment applies to sampled target/anchor windows and overlap semantics.",
        "relative_position_mode": str(CANONICAL_GEOMETRY.relative_position_mode),
        "anchor_policy": str(CANONICAL_GEOMETRY.anchor_policy),
        **json_safe_mapping(preprocess_meta),
    }

    return {
        "raw_temporal_clip": raw_temporal_clip,
        "pre_crop_resized_clip": prepared["pre_crop_resized_clip"],
        "center_cropped_working_clip": center_cropped_working_clip,
        "final_working_clip": final_working_clip,
        "target_video": target_video.to(torch.float32),
        "anchor_video": anchor_video.to(torch.float32),
        "overlap_video": overlap_video.to(torch.float32),
        "condition_video": condition_video.to(torch.float32),
        "condition_mask_video": condition_mask_video.to(torch.float32),
        "loss_mask_video": loss_mask_video.to(torch.float32),
        "relative_position": relative_position,
        "sample_meta": sample_meta,
        "target_rect": target_rect,
        "anchor_rect": anchor_rect,
        "overlap_rect": overlap,
    }


def compute_sampler_stats_report(
    *,
    accepted_samples: int,
    sample_seed: int,
    num_frames: int,
    target_height: int,
    target_width: int,
    alignment: int,
    max_trials_per_sample: int,
    working_height: int,
    working_width: int,
    dynamic_anchor_size: bool,
    anchor_size: Tuple[int, int, int, int],
    overlap_ratio: Tuple[float, float, float, float],
    minimum_overlap_hw: Tuple[int, int],
    baseline_report: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    if accepted_samples <= 0:
        raise ValueError(f"accepted_samples must be > 0, got {accepted_samples}.")
    synthetic_clip = torch.zeros((3, num_frames, working_height, working_width), dtype=torch.float32)
    outer_rng = random.Random(sample_seed)
    attempted_samples = 0
    trial_exhaustion_count = 0
    retry_counts: List[int] = []
    rejection_reason_counts: Dict[str, int] = {}
    clamp_event_counts = {"top": 0, "bottom": 0, "left": 0, "right": 0}
    dx_counts = {"left": 0, "right": 0}
    dy_counts = {"up": 0, "down": 0}
    diagonal_counts = {"up_left": 0, "up_right": 0, "down_left": 0, "down_right": 0}
    dx_zero_count = 0
    dy_zero_count = 0
    axis_touch_count = 0
    accepted_overlap_heights: List[int] = []
    accepted_overlap_widths: List[int] = []
    sampling_mode = "unknown"
    accepted = 0

    while accepted < accepted_samples:
        attempted_samples += 1
        local_rng = random.Random(outer_rng.randint(0, 2**31 - 1))
        attempts_for_sample = 0
        accepted_target_rect: Optional[WindowRect] = None
        accepted_anchor_rect: Optional[WindowRect] = None
        accepted_meta: Optional[Dict[str, Any]] = None

        while attempts_for_sample < max_trials_per_sample:
            attempts_for_sample += 1
            _, target_rect, anchor_rect, trial_meta, trial_error = sample_centered_anchor_target_trial(
                synthetic_clip,
                local_rng,
                target_height=target_height,
                target_width=target_width,
                alignment=alignment,
                dynamic_anchor_size=dynamic_anchor_size,
                anchor_size_range=anchor_size,
                overlap_ratio=overlap_ratio,
                minimum_overlap_hw=minimum_overlap_hw,
                preprocess_meta={},
            )
            for key in clamp_event_counts:
                clamp_event_counts[key] += int(trial_meta.get("clamp_event_counts", {}).get(key, 0))
            if trial_error is None:
                accepted_target_rect = target_rect
                accepted_anchor_rect = anchor_rect
                accepted_meta = trial_meta
                break
            rejection_reason_counts[trial_error] = rejection_reason_counts.get(trial_error, 0) + 1

        if accepted_target_rect is None or accepted_anchor_rect is None or accepted_meta is None:
            trial_exhaustion_count += 1
            continue

        accepted += 1
        retry_counts.append(attempts_for_sample - 1)
        sampling_mode = str(accepted_meta.get("sampling_mode", sampling_mode))
        overlap = accepted_target_rect.intersect(accepted_anchor_rect)
        assert overlap is not None
        accepted_overlap_heights.append(int(overlap.height))
        accepted_overlap_widths.append(int(overlap.width))

        anchor_center_x = accepted_anchor_rect.left + accepted_anchor_rect.width / 2.0
        anchor_center_y = accepted_anchor_rect.top + accepted_anchor_rect.height / 2.0
        target_center_x = accepted_target_rect.left + accepted_target_rect.width / 2.0
        target_center_y = accepted_target_rect.top + accepted_target_rect.height / 2.0
        dx = target_center_x - anchor_center_x
        dy = target_center_y - anchor_center_y

        if dx < 0:
            dx_counts["left"] += 1
        elif dx > 0:
            dx_counts["right"] += 1
        else:
            dx_zero_count += 1
        if dy < 0:
            dy_counts["up"] += 1
        elif dy > 0:
            dy_counts["down"] += 1
        else:
            dy_zero_count += 1
        if dx == 0 or dy == 0:
            axis_touch_count += 1
        if dx < 0 and dy < 0:
            diagonal_counts["up_left"] += 1
        elif dx > 0 and dy < 0:
            diagonal_counts["up_right"] += 1
        elif dx < 0 and dy > 0:
            diagonal_counts["down_left"] += 1
        elif dx > 0 and dy > 0:
            diagonal_counts["down_right"] += 1

    if not retry_counts:
        raise RuntimeError("Stats probe did not accept any samples.")

    retry_counts_sorted = sorted(int(value) for value in retry_counts)
    p95_index = max(0, min(len(retry_counts_sorted) - 1, int(math.ceil(0.95 * len(retry_counts_sorted))) - 1))
    horizontal_total = dx_counts["left"] + dx_counts["right"]
    vertical_total = dy_counts["up"] + dy_counts["down"]
    diagonal_total = sum(diagonal_counts.values())
    horizontal_abs_delta_ratio = 0.0 if horizontal_total == 0 else abs(dx_counts["left"] - dx_counts["right"]) / float(horizontal_total)
    vertical_abs_delta_ratio = 0.0 if vertical_total == 0 else abs(dy_counts["up"] - dy_counts["down"]) / float(vertical_total)
    diagonal_mean = float(diagonal_total) / 4.0 if diagonal_total > 0 else 0.0
    diagonal_max_abs_delta_ratio = 0.0
    if diagonal_mean > 0:
        diagonal_max_abs_delta_ratio = max(abs(count - diagonal_mean) / diagonal_mean for count in diagonal_counts.values())

    mean_retries = float(sum(retry_counts_sorted)) / float(len(retry_counts_sorted))
    trial_exhaustion_rate = float(trial_exhaustion_count) / float(attempted_samples)
    fail_reasons: List[str] = []
    if horizontal_abs_delta_ratio > 0.05:
        fail_reasons.append(
            f"horizontal parity gate failed: abs(left-right)/(left+right)={horizontal_abs_delta_ratio:.4f} > 0.05"
        )
    if vertical_abs_delta_ratio > 0.05:
        fail_reasons.append(
            f"vertical parity gate failed: abs(up-down)/(up+down)={vertical_abs_delta_ratio:.4f} > 0.05"
        )
    if diagonal_mean > 0 and diagonal_max_abs_delta_ratio > 0.10:
        fail_reasons.append(
            f"diagonal parity gate failed: max abs delta ratio={diagonal_max_abs_delta_ratio:.4f} > 0.10"
        )
    if min(accepted_overlap_heights) < int(minimum_overlap_hw[0]) or min(accepted_overlap_widths) < int(minimum_overlap_hw[1]):
        fail_reasons.append(
            "accepted overlap invariant failed: observed overlap smaller than configured minimum overlap."
        )
    if baseline_report is not None:
        baseline_mean = float(baseline_report.get("mean_retries_per_accepted", 0.0))
        baseline_p95 = int(baseline_report.get("p95_retries_per_accepted", 0))
        baseline_exhaustion_rate = float(baseline_report.get("trial_exhaustion_rate", 0.0))
        baseline_exhaustion_count = int(baseline_report.get("trial_exhaustion_count", 0))
        if mean_retries > baseline_mean + 0.25:
            fail_reasons.append(
                f"retry mean gate failed: candidate={mean_retries:.4f}, baseline={baseline_mean:.4f}, limit={baseline_mean + 0.25:.4f}"
            )
        if retry_counts_sorted[p95_index] > baseline_p95 + 2:
            fail_reasons.append(
                f"retry p95 gate failed: candidate={retry_counts_sorted[p95_index]}, baseline={baseline_p95}, limit={baseline_p95 + 2}"
            )
        if trial_exhaustion_rate > baseline_exhaustion_rate + 0.002:
            fail_reasons.append(
                f"trial exhaustion gate failed: candidate={trial_exhaustion_rate:.6f}, baseline={baseline_exhaustion_rate:.6f}, limit={baseline_exhaustion_rate + 0.002:.6f}"
            )
        if baseline_exhaustion_count == 0 and trial_exhaustion_rate > 0.002:
            fail_reasons.append(
                f"trial exhaustion hard gate failed: baseline had zero exhaustion but candidate={trial_exhaustion_rate:.6f} > 0.002000"
            )
    elif trial_exhaustion_rate > 0.002:
        fail_reasons.append(
            f"trial exhaustion hard gate failed without baseline: candidate={trial_exhaustion_rate:.6f} > 0.002000"
        )

    return {
        "mode": "stats_geometry_only",
        "geometry_authority": PRODUCTION_GEOMETRY_AUTHORITY,
        "accepted_samples": int(accepted),
        "attempted_samples": int(attempted_samples),
        "max_trials_per_sample": int(max_trials_per_sample),
        "sample_seed": int(sample_seed),
        "sampling_mode": str(sampling_mode),
        "alignment": int(alignment),
        "target_size_hw": [int(target_height), int(target_width)],
        "working_size_hw": [int(working_height), int(working_width)],
        "minimum_overlap_hw": [int(minimum_overlap_hw[0]), int(minimum_overlap_hw[1])],
        "mean_retries_per_accepted": float(mean_retries),
        "p95_retries_per_accepted": int(retry_counts_sorted[p95_index]),
        "trial_exhaustion_count": int(trial_exhaustion_count),
        "trial_exhaustion_rate": float(trial_exhaustion_rate),
        "rejection_reason_counts": rejection_reason_counts,
        "clamp_event_counts": clamp_event_counts,
        "dx_counts": dx_counts,
        "dy_counts": dy_counts,
        "diagonal_counts": diagonal_counts,
        "dx_zero_count": int(dx_zero_count),
        "dy_zero_count": int(dy_zero_count),
        "axis_touch_count": int(axis_touch_count),
        "accepted_overlap_height": {"min": int(min(accepted_overlap_heights)), "max": int(max(accepted_overlap_heights))},
        "accepted_overlap_width": {"min": int(min(accepted_overlap_widths)), "max": int(max(accepted_overlap_widths))},
        "parity": {
            "horizontal_abs_delta_ratio": float(horizontal_abs_delta_ratio),
            "vertical_abs_delta_ratio": float(vertical_abs_delta_ratio),
            "diagonal_max_abs_delta_ratio": float(diagonal_max_abs_delta_ratio),
        },
        "pass": len(fail_reasons) == 0,
        "fail_reasons": fail_reasons,
    }


# ---------------------------
# token summary helpers
# ---------------------------


def compute_condition_mask_token_summary(
    condition_mask_video: torch.Tensor,
    *,
    latent_downsample: int = 8,
    token_patch_size: Tuple[int, int, int] = (1, 2, 2),
) -> Dict[str, Any]:
    if condition_mask_video.ndim != 4:
        raise ValueError(f"Expected condition_mask_video [1,T,H,W], got {tuple(condition_mask_video.shape)}")
    num_frames = int(condition_mask_video.shape[1])
    target_height = int(condition_mask_video.shape[2])
    target_width = int(condition_mask_video.shape[3])
    latent_t = int((num_frames - 1) // 4 + 1)
    latent_h = int(target_height // latent_downsample)
    latent_w = int(target_width // latent_downsample)

    mask = condition_mask_video.unsqueeze(0)
    latent_mask = F.interpolate(mask, size=(latent_t, latent_h, latent_w), mode="nearest")
    rounded = latent_mask.round()
    if not torch.allclose(latent_mask, rounded, atol=1e-4):
        raise ValueError("condition_mask_latents contains partial values. Alignment appears broken.")

    pt, ph, pw = token_patch_size
    if latent_t % pt != 0 or latent_h % ph != 0 or latent_w % pw != 0:
        raise ValueError(
            f"Latent mask shape {(latent_t, latent_h, latent_w)} is incompatible with token patch size {token_patch_size}."
        )

    b, c, t, h, w = latent_mask.shape
    token_groups = latent_mask.view(b, c, t // pt, pt, h // ph, ph, w // pw, pw)
    token_groups = token_groups.permute(0, 2, 4, 6, 1, 3, 5, 7).reshape(b, -1, c * pt * ph * pw)
    token_min = token_groups.min(dim=-1).values
    token_max = token_groups.max(dim=-1).values
    if not torch.equal(token_min, token_max):
        partial = int((token_min != token_max).sum().item())
        raise ValueError(f"condition_mask_tokens contains partial tokens. partial_count={partial}")
    token_mask = token_min
    known_token_sum = float(token_mask.sum().item())
    token_count = int(token_mask.numel())
    return {
        "condition_mask_latents_shape": [int(dim) for dim in latent_mask.shape],
        "condition_mask_tokens_shape": [int(dim) for dim in token_mask.shape],
        "known_token_sum": known_token_sum,
        "token_count": token_count,
        "known_ratio": 0.0 if token_count == 0 else known_token_sum / float(token_count),
    }


# ---------------------------
# visualization assembly
# ---------------------------


def fit_image_into_panel(image: Image.Image, panel_size: Tuple[int, int], *, background: Tuple[int, int, int] = (18, 18, 18)) -> Image.Image:
    panel_w, panel_h = panel_size
    scale = min(panel_w / image.width, panel_h / image.height)
    resized_w = max(1, int(round(image.width * scale)))
    resized_h = max(1, int(round(image.height * scale)))
    resized = image.resize((resized_w, resized_h), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", panel_size, background)
    paste_left = (panel_w - resized_w) // 2
    paste_top = (panel_h - resized_h) // 2
    canvas.paste(resized, (paste_left, paste_top))
    return canvas


def add_label(image: Image.Image, label: str) -> Image.Image:
    image = image.convert("RGB")
    draw = ImageDraw.Draw(image)
    text_h = 36
    draw.rectangle((0, 0, image.width, text_h), fill=(0, 0, 0))
    draw.text((8, 7), label, fill=(255, 255, 255))
    return image


def build_panel(image: Image.Image, label: str, panel_size: Tuple[int, int]) -> Image.Image:
    return add_label(fit_image_into_panel(image, panel_size), label)


def draw_windows_on_source(
    image: Image.Image,
    *,
    target_rect: WindowRect,
    anchor_rect: WindowRect,
    overlap_rect: Optional[WindowRect],
) -> Image.Image:
    base = image.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    if overlap_rect is not None:
        draw.rectangle(
            (overlap_rect.left, overlap_rect.top, overlap_rect.right, overlap_rect.bottom),
            fill=(255, 255, 0, 72),
        )

    line_w = max(4, min(base.width, base.height) // 180)
    draw.rectangle(
        (target_rect.left, target_rect.top, target_rect.right, target_rect.bottom),
        outline=(255, 70, 70, 255),
        width=line_w,
    )
    draw.rectangle(
        (anchor_rect.left, anchor_rect.top, anchor_rect.right, anchor_rect.bottom),
        outline=(70, 255, 255, 255),
        width=line_w,
    )
    draw.text((target_rect.left + 8, max(0, target_rect.top + 8)), "target", fill=(255, 70, 70, 255))
    draw.text((anchor_rect.left + 8, max(0, anchor_rect.top + 36)), "anchor", fill=(70, 255, 255, 255))
    if overlap_rect is not None:
        draw.text((overlap_rect.left + 8, max(0, overlap_rect.top + 64)), "overlap", fill=(255, 255, 0, 255))
    composed = Image.alpha_composite(base, overlay)
    return composed.convert("RGB")


def build_text_panel(lines: Sequence[str], panel_size: Tuple[int, int]) -> Image.Image:
    canvas = Image.new("RGB", panel_size, (18, 18, 18))
    draw = ImageDraw.Draw(canvas)
    y = 8
    for line in lines:
        draw.text((8, y), line, fill=(255, 255, 255))
        y += 18
        if y > panel_size[1] - 20:
            break
    return add_label(canvas, "relative_position / sample_meta")


def compose_overview_frame(
    *,
    raw_frame: Image.Image,
    pre_crop_resized_frame: Image.Image,
    center_cropped_working_frame: Image.Image,
    final_working_frame: Image.Image,
    final_working_with_windows_frame: Image.Image,
    target_frame: Image.Image,
    anchor_frame: Image.Image,
    overlap_frame: Image.Image,
    condition_mask_frame: Image.Image,
    condition_frame: Image.Image,
    loss_mask_frame: Image.Image,
    info_panel: Image.Image,
    panel_size: Tuple[int, int],
    labels: Mapping[str, str],
) -> Image.Image:
    panels = [
        build_panel(raw_frame, labels["raw"], panel_size),
        build_panel(pre_crop_resized_frame, labels["pre_crop_resized"], panel_size),
        build_panel(center_cropped_working_frame, labels["center_cropped_working"], panel_size),
        build_panel(final_working_frame, labels["final_working"], panel_size),
        build_panel(final_working_with_windows_frame, labels["working_with_windows"], panel_size),
        build_panel(target_frame, labels["target"], panel_size),
        build_panel(anchor_frame, labels["anchor"], panel_size),
        build_panel(overlap_frame, labels["overlap"], panel_size),
        build_panel(condition_mask_frame, labels["condition_mask"], panel_size),
        build_panel(condition_frame, labels["condition_video"], panel_size),
        build_panel(loss_mask_frame, labels["loss_mask"], panel_size),
        info_panel,
    ]
    cols = 4
    rows = math.ceil(len(panels) / cols)
    panel_w, panel_h = panel_size
    canvas = Image.new("RGB", (cols * panel_w, rows * panel_h), (10, 10, 10))
    for idx, panel in enumerate(panels):
        row = idx // cols
        col = idx % cols
        canvas.paste(panel, (col * panel_w, row * panel_h))
    return canvas


def select_frame_indices(num_frames: int, count: int) -> List[int]:
    if num_frames <= 0:
        return []
    if count <= 1:
        return [0]
    indices = []
    for i in range(count):
        position = int(round(i * (num_frames - 1) / (count - 1)))
        indices.append(position)
    return sorted(set(indices))


def json_safe_mapping(payload: Mapping[str, Any]) -> Dict[str, Any]:
    safe: Dict[str, Any] = {}
    for key, value in payload.items():
        if isinstance(value, torch.Tensor):
            continue
        safe[key] = value
    return safe


def parse_rect(value: Optional[str]) -> Optional[WindowRect]:
    if value is None:
        return None
    parts = [int(part.strip()) for part in value.split(",")]
    if len(parts) != 4:
        raise ValueError(f"Expected rect format 'top,left,height,width', got: {value}")
    return WindowRect(top=parts[0], left=parts[1], height=parts[2], width=parts[3])


# ---------------------------
# main inspector flow
# ---------------------------


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Visualize Wan outpaint sample geometry and masks "
            f"(canonical internal canvas {format_hw(*CANONICAL_GEOMETRY.internal_canvas_size_hw)}, "
            f"export {format_hw(*CANONICAL_GEOMETRY.export_size_hw)})."
        )
    )
    parser.add_argument("--metadata_path", type=str, default=str(DEFAULT_METADATA_PATH), help="CSV with video_path/caption or video/prompt columns.")
    parser.add_argument("--base_path", type=str, default=None, help="Optional base path used to resolve relative video paths.")
    parser.add_argument("--row_index", type=int, default=0, help="Which CSV row to inspect.")
    parser.add_argument("--sample_seed", type=int, default=0, help="Seed used for clip start + spatial sample geometry.")
    parser.add_argument("--sample_index", type=int, default=None, help="Optional explicit sample index stored in metadata.")
    parser.add_argument("--clip_start", type=int, default=None, help="Optional explicit clip start. If omitted, mimics train.py random clip sampling.")
    parser.add_argument("--num_frames", type=int, default=81, help="Exact contiguous clip length.")
    parser.add_argument("--height", type=int, default=CANONICAL_GEOMETRY.tile_size_hw[0], help="Target window height.")
    parser.add_argument("--width", type=int, default=CANONICAL_GEOMETRY.tile_size_hw[1], help="Target window width.")
    parser.add_argument("--sample_size", type=int, nargs=2, default=CANONICAL_GEOMETRY.internal_canvas_size_hw, metavar=("H", "W"), help="Canonical working clip size after shorter-side resize + center-crop.")
    parser.add_argument("--anchor_size", type=int, nargs=4, default=CANONICAL_GEOMETRY.anchor_size, metavar=("H0", "H1", "W0", "W1"), help="Dynamic anchor size endpoints. Order may be descending, matching the canonical centered-anchor config.")
    parser.add_argument("--overlap_ratio", type=float, nargs=4, default=CANONICAL_GEOMETRY.overlap_ratio, metavar=("OH0", "OH1", "OW0", "OW1"), help=f"Overlap ratio endpoints copied from the canonical outpaint sample builder. Actual sampled overlap is additionally constrained to at least {CANONICAL_GEOMETRY.tile_overlap}px per axis.")
    parser.add_argument("--disable_dynamic_anchor_size", action="store_true", help="Use max anchor size instead of random dynamic anchor size.")
    parser.add_argument("--window_alignment", type=int, default=16, help="Spatial alignment in pixels.")
    parser.add_argument("--max_anchor_sampling_trials", type=int, default=256, help="Anchor sampling retry budget.")
    parser.add_argument("--target_rect", type=str, default=None, help="Optional explicit target rect: top,left,height,width")
    parser.add_argument("--anchor_rect", type=str, default=None, help="Optional explicit anchor rect: top,left,height,width")
    parser.add_argument("--selected_frame_count", type=int, default=3, help="How many representative frame PNG sets to save.")
    parser.add_argument("--panel_size", type=int, default=320, help="Overview panel size in pixels.")
    parser.add_argument("--fps", type=float, default=None, help="Optional output FPS override.")
    parser.add_argument("--save_component_videos", action="store_true", help="Also save per-component MP4 previews in addition to the overview MP4.")
    parser.add_argument("--output_dir", type=str, default=None, help="Directory to save inspection outputs.")
    parser.add_argument("--stats-mode", action="store_true", help="Run geometry-only sampler stats without CSV loading, ffprobe, decode, or rendering.")
    parser.add_argument("--accepted-samples", type=int, default=20000, help="Accepted sample count target for --stats-mode.")
    parser.add_argument("--baseline-stats-json", type=str, default=None, help="Optional baseline stats JSON path used for retry/exhaustion gates in --stats-mode.")
    return parser


def main() -> None:
    parser = build_argparser()
    args = parser.parse_args()

    if args.stats_mode:
        working_height, working_width = int(args.sample_size[0]), int(args.sample_size[1])
        output_dir = Path(args.output_dir) if args.output_dir is not None else (
            THIS_FILE.parent / "sample_outputs" / f"stats_seed{args.sample_seed}_working{format_hw(working_height, working_width)}_target{format_hw(args.height, args.width)}"
        )
        ensure_dir(output_dir)
        baseline_report = None
        if args.baseline_stats_json is not None:
            baseline_report = json.loads(Path(args.baseline_stats_json).read_text(encoding="utf-8"))
        report = compute_sampler_stats_report(
            accepted_samples=int(args.accepted_samples),
            sample_seed=int(args.sample_seed),
            num_frames=int(args.num_frames),
            target_height=int(args.height),
            target_width=int(args.width),
            alignment=int(args.window_alignment),
            max_trials_per_sample=int(args.max_anchor_sampling_trials),
            working_height=int(working_height),
            working_width=int(working_width),
            dynamic_anchor_size=not args.disable_dynamic_anchor_size,
            anchor_size=tuple(int(value) for value in args.anchor_size),
            overlap_ratio=tuple(float(value) for value in args.overlap_ratio),
            minimum_overlap_hw=(int(CANONICAL_GEOMETRY.tile_overlap), int(CANONICAL_GEOMETRY.tile_overlap)),
            baseline_report=baseline_report,
        )
        summary_path = output_dir / "stats_summary.json"
        summary_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        stdout_payload = dict(report)
        stdout_payload["summary_path"] = str(summary_path)
        print(json.dumps(stdout_payload, ensure_ascii=False, indent=2))
        raise SystemExit(0 if report["pass"] else 1)

    metadata_path = Path(args.metadata_path).resolve()
    if not metadata_path.exists():
        raise FileNotFoundError(f"metadata path does not exist: {metadata_path}")
    base_path = Path(args.base_path).resolve() if args.base_path is not None else metadata_path.parent

    rows = read_csv_rows(metadata_path)
    if args.row_index < 0 or args.row_index >= len(rows):
        raise IndexError(f"row_index={args.row_index} is out of range for CSV length {len(rows)}")
    row = normalize_csv_row_aliases(rows[args.row_index])
    video_path = resolve_video_path(base_path, str(row["video"]))
    if not video_path.exists():
        raise FileNotFoundError(f"video file does not exist: {video_path}")

    sample_index = args.sample_index if args.sample_index is not None else args.row_index
    working_height, working_width = int(args.sample_size[0]), int(args.sample_size[1])
    output_dir = Path(args.output_dir) if args.output_dir is not None else (
        THIS_FILE.parent / "sample_outputs" / f"{metadata_path.stem}_row{args.row_index:04d}_seed{args.sample_seed}_working{format_hw(working_height, working_width)}_target{format_hw(args.height, args.width)}"
    )
    ensure_dir(output_dir)
    ensure_dir(output_dir / "selected_frames")
    ensure_dir(output_dir / "videos")

    probe = probe_video(video_path)
    if probe.num_frames < args.num_frames:
        raise ValueError(
            f"Video {video_path} has only {probe.num_frames} frames, but num_frames={args.num_frames} is required."
        )
    if args.clip_start is None:
        clip_rng = random.Random(args.sample_seed)
        clip_start = clip_rng.randint(0, probe.num_frames - args.num_frames)
    else:
        clip_start = int(args.clip_start)
    decoded = decode_contiguous_clip(video_path, start_frame=clip_start, num_frames=args.num_frames, probe=probe)

    sample = build_sample(
        decoded.frames,
        sample_seed=args.sample_seed,
        sample_index=sample_index,
        num_frames=args.num_frames,
        target_height=args.height,
        target_width=args.width,
        alignment=args.window_alignment,
        max_anchor_sampling_trials=args.max_anchor_sampling_trials,
        working_height=working_height,
        working_width=working_width,
        dynamic_anchor_size=not args.disable_dynamic_anchor_size,
        anchor_size=tuple(int(value) for value in args.anchor_size),
        overlap_ratio=tuple(float(value) for value in args.overlap_ratio),
        minimum_overlap_hw=(int(CANONICAL_GEOMETRY.tile_overlap), int(CANONICAL_GEOMETRY.tile_overlap)),
        original_size=(probe.height, probe.width),
        explicit_target_rect=parse_rect(args.target_rect),
        explicit_anchor_rect=parse_rect(args.anchor_rect),
    )

    target_rect: WindowRect = sample["target_rect"]
    anchor_rect: WindowRect = sample["anchor_rect"]
    overlap_rect: WindowRect = sample["overlap_rect"]
    sample["sample_meta"]["source_video_path"] = str(video_path)
    sample["sample_meta"]["source_fps"] = float(probe.fps)
    sample["sample_meta"]["external_clip_start"] = int(decoded.clip_start)

    token_summary = compute_condition_mask_token_summary(sample["condition_mask_video"])
    panel_size = (int(args.panel_size), int(args.panel_size))
    fps = float(args.fps if args.fps is not None else probe.fps)

    raw_h, raw_w = int(sample["raw_temporal_clip"].shape[-2]), int(sample["raw_temporal_clip"].shape[-1])
    pre_crop_h, pre_crop_w = int(sample["pre_crop_resized_clip"].shape[-2]), int(sample["pre_crop_resized_clip"].shape[-1])
    center_h, center_w = int(sample["center_cropped_working_clip"].shape[-2]), int(sample["center_cropped_working_clip"].shape[-1])
    final_h, final_w = int(sample["final_working_clip"].shape[-2]), int(sample["final_working_clip"].shape[-1])
    if final_h != int(args.sample_size[0]) or final_w != int(args.sample_size[1]):
        raise AssertionError(
            f"Inspector expected final_working_size_hw to stay fixed at sample_size={tuple(args.sample_size)}, got {(final_h, final_w)}."
        )
    target_h, target_w = int(sample["target_video"].shape[-2]), int(sample["target_video"].shape[-1])
    anchor_h, anchor_w = int(sample["anchor_video"].shape[-2]), int(sample["anchor_video"].shape[-1])
    overlap_h, overlap_w = int(sample["overlap_video"].shape[-2]), int(sample["overlap_video"].shape[-1])

    labels = {
        "raw": f"raw clip {format_hw(raw_h, raw_w)}",
        "pre_crop_resized": f"shorter-side resize {format_hw(pre_crop_h, pre_crop_w)}",
        "center_cropped_working": f"center-crop working {format_hw(center_h, center_w)}",
        "final_working": f"final working used {format_hw(final_h, final_w)}",
        "working_with_windows": f"working+windows {format_hw(final_h, final_w)}",
        "target": f"target window {format_hw(target_h, target_w)}",
        "anchor": f"anchor window {format_hw(anchor_h, anchor_w)}",
        "overlap": f"overlap region {format_hw(overlap_h, overlap_w)}",
        "condition_mask": f"condition mask {format_hw(target_h, target_w)}",
        "condition_video": f"condition video {format_hw(target_h, target_w)}",
        "loss_mask": f"loss mask {format_hw(target_h, target_w)}",
    }

    raw_frames: List[Image.Image] = []
    pre_crop_resized_frames: List[Image.Image] = []
    center_cropped_working_frames: List[Image.Image] = []
    final_working_frames: List[Image.Image] = []
    final_working_with_windows_frames: List[Image.Image] = []
    target_frames: List[Image.Image] = []
    anchor_frames: List[Image.Image] = []
    overlap_frames: List[Image.Image] = []
    condition_frames: List[Image.Image] = []
    condition_mask_frames: List[Image.Image] = []
    loss_mask_frames: List[Image.Image] = []
    overview_frames: List[Image.Image] = []

    num_frames = int(sample["target_video"].shape[1])
    render_bar = tqdm(range(num_frames), desc="render-inspection", dynamic_ncols=True)
    for frame_id in render_bar:
        raw_frame = tensor_frame_to_pil(sample["raw_temporal_clip"][:, frame_id])
        pre_crop_resized_frame = tensor_frame_to_pil(sample["pre_crop_resized_clip"][:, frame_id])
        center_cropped_working_frame = tensor_frame_to_pil(sample["center_cropped_working_clip"][:, frame_id])
        final_working_frame = tensor_frame_to_pil(sample["final_working_clip"][:, frame_id])
        final_working_with_windows_frame = draw_windows_on_source(
            final_working_frame,
            target_rect=target_rect,
            anchor_rect=anchor_rect,
            overlap_rect=overlap_rect,
        )

        target_frame = tensor_frame_to_pil(sample["target_video"][:, frame_id])
        anchor_frame = tensor_frame_to_pil(sample["anchor_video"][:, frame_id])
        overlap_frame = tensor_frame_to_pil(sample["overlap_video"][:, frame_id])
        condition_frame = tensor_frame_to_pil(sample["condition_video"][:, frame_id])
        condition_mask_frame = mask_frame_to_pil(sample["condition_mask_video"][:, frame_id])
        loss_mask_frame = mask_frame_to_pil(sample["loss_mask_video"][:, frame_id])

        info_lines = [
            f"relative_position={sample['relative_position']}",
            f"sample_seed={args.sample_seed}, clip_start={decoded.clip_start}",
            f"raw={format_hw(raw_h, raw_w)} -> resize={format_hw(pre_crop_h, pre_crop_w)}",
            f"center_crop={format_hw(center_h, center_w)} -> final={format_hw(final_h, final_w)}",
            f"target={format_hw(target_h, target_w)} @ ({target_rect.top},{target_rect.left})",
            f"anchor={format_hw(anchor_h, anchor_w)} @ ({anchor_rect.top},{anchor_rect.left})",
            f"overlap={format_hw(overlap_h, overlap_w)} @ ({overlap_rect.top},{overlap_rect.left})",
            f"initial_resize_scale={sample['sample_meta'].get('initial_resize_scale'):.6f}",
            f"crop_offset={sample['sample_meta'].get('crop_offset')}",
            f"known_ratio={token_summary['known_ratio']:.4f}",
        ]
        info_panel = build_text_panel(info_lines, panel_size)

        raw_frames.append(raw_frame)
        pre_crop_resized_frames.append(pre_crop_resized_frame)
        center_cropped_working_frames.append(center_cropped_working_frame)
        final_working_frames.append(final_working_frame)
        final_working_with_windows_frames.append(final_working_with_windows_frame)
        target_frames.append(target_frame)
        anchor_frames.append(anchor_frame)
        overlap_frames.append(overlap_frame)
        condition_frames.append(condition_frame)
        condition_mask_frames.append(condition_mask_frame)
        loss_mask_frames.append(loss_mask_frame)
        overview_frames.append(
            compose_overview_frame(
                raw_frame=raw_frame,
                pre_crop_resized_frame=pre_crop_resized_frame,
                center_cropped_working_frame=center_cropped_working_frame,
                final_working_frame=final_working_frame,
                final_working_with_windows_frame=final_working_with_windows_frame,
                target_frame=target_frame,
                anchor_frame=anchor_frame,
                overlap_frame=overlap_frame,
                condition_mask_frame=condition_mask_frame,
                condition_frame=condition_frame,
                loss_mask_frame=loss_mask_frame,
                info_panel=info_panel,
                panel_size=panel_size,
                labels=labels,
            )
        )
        render_bar.set_postfix({
            "target": f"{target_rect.top},{target_rect.left}",
            "anchor": f"{anchor_rect.top},{anchor_rect.left}",
            "final": format_hw(final_h, final_w),
        })

    overview_h, overview_w = overview_frames[0].height, overview_frames[0].width
    overview_path = output_dir / "videos" / f"11_overview_grid_{format_hw(overview_h, overview_w)}.mp4"
    save_video_ffmpeg(overview_frames, overview_path, fps=fps)

    if args.save_component_videos:
        component_videos = {
            f"00_raw_clip_{format_hw(raw_h, raw_w)}.mp4": raw_frames,
            f"01_pre_crop_resized_clip_{format_hw(pre_crop_h, pre_crop_w)}.mp4": pre_crop_resized_frames,
            f"02_center_cropped_working_clip_{format_hw(center_h, center_w)}.mp4": center_cropped_working_frames,
            f"03_final_working_clip_used_{format_hw(final_h, final_w)}.mp4": final_working_frames,
            f"04_final_working_with_windows_{format_hw(final_h, final_w)}.mp4": final_working_with_windows_frames,
            f"05_target_window_{format_hw(target_h, target_w)}.mp4": target_frames,
            f"06_anchor_window_{format_hw(anchor_h, anchor_w)}.mp4": anchor_frames,
            f"07_overlap_region_{format_hw(overlap_h, overlap_w)}.mp4": overlap_frames,
            f"08_condition_mask_{format_hw(target_h, target_w)}.mp4": condition_mask_frames,
            f"09_condition_video_{format_hw(target_h, target_w)}.mp4": condition_frames,
            f"10_loss_mask_{format_hw(target_h, target_w)}.mp4": loss_mask_frames,
        }
        for name, frames in tqdm(component_videos.items(), desc="save-component-videos", dynamic_ncols=True):
            save_video_ffmpeg(frames, output_dir / "videos" / name, fps=fps)

    selected_indices = select_frame_indices(num_frames, args.selected_frame_count)
    contact_rows: List[Image.Image] = []
    for frame_id in selected_indices:
        frame_tag = f"frame_{frame_id:04d}"
        selected_dir = output_dir / "selected_frames" / frame_tag
        ensure_dir(selected_dir)

        selected_images = {
            f"raw_clip_{format_hw(raw_h, raw_w)}.png": raw_frames[frame_id],
            f"pre_crop_resized_clip_{format_hw(pre_crop_h, pre_crop_w)}.png": pre_crop_resized_frames[frame_id],
            f"center_cropped_working_clip_{format_hw(center_h, center_w)}.png": center_cropped_working_frames[frame_id],
            f"final_working_clip_used_{format_hw(final_h, final_w)}.png": final_working_frames[frame_id],
            f"final_working_with_windows_{format_hw(final_h, final_w)}.png": final_working_with_windows_frames[frame_id],
            f"target_window_{format_hw(target_h, target_w)}.png": target_frames[frame_id],
            f"anchor_window_{format_hw(anchor_h, anchor_w)}.png": anchor_frames[frame_id],
            f"overlap_region_{format_hw(overlap_h, overlap_w)}.png": overlap_frames[frame_id],
            f"condition_mask_{format_hw(target_h, target_w)}.png": condition_mask_frames[frame_id],
            f"condition_video_{format_hw(target_h, target_w)}.png": condition_frames[frame_id],
            f"loss_mask_{format_hw(target_h, target_w)}.png": loss_mask_frames[frame_id],
            f"overview_grid_{format_hw(overview_h, overview_w)}.png": overview_frames[frame_id],
        }
        for name, image in selected_images.items():
            image.save(selected_dir / name)
        contact_rows.append(overview_frames[frame_id])

    if contact_rows:
        contact_width = max(image.width for image in contact_rows)
        contact_height = sum(image.height for image in contact_rows)
        contact_sheet = Image.new("RGB", (contact_width, contact_height), (8, 8, 8))
        cursor_y = 0
        for image in contact_rows:
            contact_sheet.paste(image, (0, cursor_y))
            cursor_y += image.height
        contact_sheet_path = output_dir / f"overview_contact_sheet_{format_hw(contact_height, contact_width)}.png"
        contact_sheet.save(contact_sheet_path)
    else:
        contact_sheet_path = output_dir / "overview_contact_sheet.png"

    relative_position_path = output_dir / f"12_relative_position_target_{format_hw(target_h, target_w)}_anchor_{format_hw(anchor_h, anchor_w)}.json"
    sample_meta_path = output_dir / f"13_sample_meta_working_{format_hw(final_h, final_w)}_target_{format_hw(target_h, target_w)}_anchor_{format_hw(anchor_h, anchor_w)}.json"
    relative_position_path.write_text(json.dumps(sample["relative_position"], ensure_ascii=False, indent=2), encoding="utf-8")
    sample_meta_path.write_text(json.dumps(sample["sample_meta"], ensure_ascii=False, indent=2), encoding="utf-8")

    summary = {
        "metadata_path": str(metadata_path),
        "row_index": int(args.row_index),
        "prompt": str(row["prompt"]),
        "video_path": str(video_path),
        "probe": {
            "width": int(probe.width),
            "height": int(probe.height),
            "num_frames": int(probe.num_frames),
            "fps": float(probe.fps),
        },
        "clip_start": int(decoded.clip_start),
        "sample_seed": int(args.sample_seed),
        "sample_index": int(sample_index),
        "target_rect": target_rect.to_dict(),
        "anchor_rect": anchor_rect.to_dict(),
        "overlap_rect": overlap_rect.to_dict(),
        "relative_position": sample["relative_position"],
        "sample_meta": sample["sample_meta"],
        "condition_mask_token_summary": token_summary,
        "actual_train_path": {
            "uses_shorter_side_resize": True,
            "uses_center_crop": True,
            "uses_dynamic_anchor_size": not args.disable_dynamic_anchor_size,
            "uses_overlap_driven_coverage_resize": False,
            "geometry_authority": PRODUCTION_GEOMETRY_AUTHORITY,
            "notes": "This inspector mirrors the canonical training path: raw clip -> shorter-side resize -> center crop to sample_size -> centered dynamic anchor + canonical target tile inside the fixed internal working clip.",
        },
        "saved_outputs": {
            "overview_video": str(overview_path),
            "overview_contact_sheet": str(contact_sheet_path),
            "relative_position_json": str(relative_position_path),
            "sample_meta_json": str(sample_meta_path),
            "selected_frames_dir": str(output_dir / "selected_frames"),
            "videos_dir": str(output_dir / "videos"),
        },
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "prompt.txt").write_text(str(row["prompt"]), encoding="utf-8")

    print(json.dumps({
        "output_dir": str(output_dir),
        "overview_video": str(overview_path),
        "selected_frames_dir": str(output_dir / "selected_frames"),
        "summary_path": str(summary_path),
        "relative_position_path": str(relative_position_path),
        "sample_meta_path": str(sample_meta_path),
        "target_rect": target_rect.to_dict(),
        "anchor_rect": anchor_rect.to_dict(),
        "overlap_rect": overlap_rect.to_dict(),
        "final_working_size_hw": [final_h, final_w],
        "sampled_anchor_size_hw": [anchor_h, anchor_w],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
