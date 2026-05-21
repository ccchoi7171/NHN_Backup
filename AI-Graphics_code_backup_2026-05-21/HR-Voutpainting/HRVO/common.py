from __future__ import annotations

import json
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn.functional as F

CANVAS_HW: tuple[int, int] = (1088, 1920)
CANVAS_EXPORT_HW: tuple[int, int] = (1080, 1920)
TARGET_HW: tuple[int, int] = (512, 512)
VACE_HW: tuple[int, int] = (480, 832)
WINDOW_ALIGNMENT: int = 16
DEFAULT_NUM_FRAMES: int = 81
DEFAULT_FPS: int = 16
SOURCE_RECT_TOP = (CANVAS_HW[0] - TARGET_HW[0]) // 2
SOURCE_RECT_LEFT = (CANVAS_HW[1] - TARGET_HW[1]) // 2


@dataclass(frozen=True)
class Rect:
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

    @property
    def hw(self) -> tuple[int, int]:
        return (self.height, self.width)

    @property
    def center_yx(self) -> tuple[float, float]:
        return (self.top + self.height / 2.0, self.left + self.width / 2.0)

    def to_dict(self) -> dict:
        return {
            "top": self.top,
            "left": self.left,
            "height": self.height,
            "width": self.width,
            "bottom": self.bottom,
            "right": self.right,
        }

    def clamp_within(self, canvas_hw: tuple[int, int]) -> "Rect":
        h, w = canvas_hw
        top = min(max(self.top, 0), h - self.height)
        left = min(max(self.left, 0), w - self.width)
        return Rect(top=top, left=left, height=self.height, width=self.width)

    def intersection(self, other: "Rect") -> "Rect | None":
        top = max(self.top, other.top)
        left = max(self.left, other.left)
        bottom = min(self.bottom, other.bottom)
        right = min(self.right, other.right)
        if bottom <= top or right <= left:
            return None
        return Rect(top=top, left=left, height=bottom - top, width=right - left)


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def ensure_diffsynth_on_path() -> Path:
    root = repo_root()
    diffsynth_root = root / "diffsynth"
    if str(diffsynth_root) not in sys.path:
        sys.path.insert(0, str(diffsynth_root))
    return diffsynth_root


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def align_down(value: int, alignment: int = WINDOW_ALIGNMENT) -> int:
    return (value // alignment) * alignment


def align_up(value: int, alignment: int = WINDOW_ALIGNMENT) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def clamp_aligned(value: int, lo: int, hi: int, alignment: int = WINDOW_ALIGNMENT) -> int:
    value = align_down(value, alignment)
    lo = align_up(lo, alignment)
    hi = align_down(hi, alignment)
    return max(lo, min(value, hi))


def centered_source_rect() -> Rect:
    return Rect(top=SOURCE_RECT_TOP, left=SOURCE_RECT_LEFT, height=TARGET_HW[0], width=TARGET_HW[1])


def crop_video(video: torch.Tensor, rect: Rect) -> torch.Tensor:
    return video[:, :, rect.top:rect.bottom, rect.left:rect.right]


def paste_video(canvas: torch.Tensor, patch: torch.Tensor, rect: Rect) -> torch.Tensor:
    canvas = canvas.clone()
    canvas[:, :, rect.top:rect.bottom, rect.left:rect.right] = patch
    return canvas


def pad_video_to_canvas(video: torch.Tensor, canvas_hw: tuple[int, int] = CANVAS_HW) -> torch.Tensor:
    _, _, h, w = video.shape
    target_h, target_w = canvas_hw
    if (h, w) == (target_h, target_w):
        return video
    if w != target_w:
        raise ValueError(f"Expected width={target_w}, got {w}.")
    if h > target_h:
        top = (h - target_h) // 2
        return video[:, :, top:top + target_h, :]
    pad_total = target_h - h
    pad_top = pad_total // 2
    pad_bottom = pad_total - pad_top
    return F.pad(video, (0, 0, pad_top, pad_bottom), mode="replicate")


def resize_video(video: torch.Tensor, size_hw: tuple[int, int], mode: str = "bilinear") -> torch.Tensor:
    c, t, h, w = video.shape
    x = video.permute(1, 0, 2, 3)
    x = F.interpolate(x, size=size_hw, mode=mode, align_corners=False if mode in {"bilinear", "bicubic"} else None)
    return x.permute(1, 0, 2, 3).contiguous()


def normalize_video_uint8(video_uint8: torch.Tensor) -> torch.Tensor:
    if video_uint8.dtype != torch.uint8:
        raise TypeError(f"Expected uint8 tensor, got {video_uint8.dtype}.")
    return video_uint8.float().div(127.5).sub(1.0)


def denormalize_video(video: torch.Tensor) -> torch.Tensor:
    return video.add(1.0).mul(127.5).clamp(0, 255).to(torch.uint8)


def read_video_tensor(video_path: str | os.PathLike[str], num_frames: int = DEFAULT_NUM_FRAMES, start_frame: int | None = None) -> torch.Tensor:
    reader = imageio.get_reader(str(video_path))
    try:
        meta = reader.get_meta_data()
        total_frames = meta.get("nframes")
        if total_frames in (None, float("inf")):
            frames = [frame for frame in reader]
        else:
            frames = []
            if start_frame is None:
                if total_frames <= num_frames:
                    start_frame = 0
                else:
                    start_frame = random.randint(0, total_frames - num_frames)
            for idx, frame in enumerate(reader):
                if idx < start_frame:
                    continue
                frames.append(frame)
                if len(frames) >= num_frames:
                    break
        if len(frames) < num_frames:
            raise ValueError(f"{video_path} has only {len(frames)} frames, expected at least {num_frames}.")
        frames = frames[:num_frames]
    finally:
        reader.close()
    array = np.stack(frames, axis=0)
    tensor = torch.from_numpy(array).permute(3, 0, 1, 2).contiguous()
    return normalize_video_uint8(tensor)


def center_crop_square_video(video: torch.Tensor, size: int = 512) -> torch.Tensor:
    _, _, h, w = video.shape
    crop = min(h, w)
    top = max((h - crop) // 2, 0)
    left = max((w - crop) // 2, 0)
    video = video[:, :, top:top + crop, left:left + crop]
    return resize_video(video, (size, size), mode="bilinear")


def write_video_tensor(video: torch.Tensor, path: str | os.PathLike[str], fps: int = DEFAULT_FPS) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    video_uint8 = denormalize_video(video.detach().cpu())
    frames = video_uint8.permute(1, 2, 3, 0).numpy()
    writer = imageio.get_writer(str(path), fps=fps, codec="libx264", quality=7, macro_block_size=1)
    try:
        for frame in frames:
            writer.append_data(frame)
    finally:
        writer.close()


def known_mask_from_rects(target_rect: Rect, anchor_rect: Rect, num_frames: int, canvas_hw: tuple[int, int] = CANVAS_HW) -> torch.Tensor:
    overlap = target_rect.intersection(anchor_rect)
    mask = torch.zeros((1, num_frames, target_rect.height, target_rect.width), dtype=torch.float32)
    if overlap is None:
        return mask
    local_top = overlap.top - target_rect.top
    local_left = overlap.left - target_rect.left
    mask[:, :, local_top:local_top + overlap.height, local_left:local_left + overlap.width] = 1.0
    return mask


def downsample_mask_video(mask_video: torch.Tensor, target_thw: tuple[int, int, int]) -> torch.Tensor:
    if mask_video.dim() != 4:
        raise ValueError(f"Expected [1, T, H, W], got {tuple(mask_video.shape)}")
    t_out, h_out, w_out = target_thw
    x = mask_video.unsqueeze(1)
    x = F.interpolate(x, size=(t_out, h_out, w_out), mode="nearest")
    return x


def build_relative_position_vector(target_rect: Rect, anchor_rect: Rect) -> torch.Tensor:
    dy = float(anchor_rect.top - target_rect.top)
    dx = float(anchor_rect.left - target_rect.left)
    vector = torch.tensor([
        dy / CANVAS_HW[0],
        dx / CANVAS_HW[1],
        anchor_rect.height / CANVAS_HW[0],
        anchor_rect.width / CANVAS_HW[1],
        target_rect.height / CANVAS_HW[0],
        target_rect.width / CANVAS_HW[1],
    ], dtype=torch.float32)
    return vector


def build_token_positions(rect: Rect, temporal_tokens: int, spatial_hw: tuple[int, int], canvas_hw: tuple[int, int] = CANVAS_HW) -> torch.Tensor:
    h_tokens, w_tokens = spatial_hw
    ys = torch.linspace(rect.top + rect.height / (2 * h_tokens), rect.bottom - rect.height / (2 * h_tokens), h_tokens)
    xs = torch.linspace(rect.left + rect.width / (2 * w_tokens), rect.right - rect.width / (2 * w_tokens), w_tokens)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    pos = torch.stack([yy / canvas_hw[0], xx / canvas_hw[1]], dim=-1).view(1, 1, h_tokens * w_tokens, 2)
    pos = pos.repeat(1, temporal_tokens, 1, 1).view(1, temporal_tokens * h_tokens * w_tokens, 2)
    return pos.float()


def crop_or_pad_rect(rect: Rect, canvas_hw: tuple[int, int], min_hw: tuple[int, int], max_hw: tuple[int, int]) -> Rect:
    h = min(max(rect.height, min_hw[0]), max_hw[0])
    w = min(max(rect.width, min_hw[1]), max_hw[1])
    return Rect(top=rect.top, left=rect.left, height=h, width=w).clamp_within(canvas_hw)


def compute_known_bbox(mask_video: torch.Tensor, min_hw: tuple[int, int] = TARGET_HW, max_hw: tuple[int, int] = (1080, 1080)) -> Rect:
    if mask_video.dim() != 4:
        raise ValueError(f"Expected mask [1, T, H, W], got {tuple(mask_video.shape)}")
    spatial = mask_video[0].amax(dim=0)
    nz = torch.nonzero(spatial > 0.5)
    if nz.numel() == 0:
        return centered_source_rect()
    top = int(nz[:, 0].min().item())
    bottom = int(nz[:, 0].max().item()) + 1
    left = int(nz[:, 1].min().item())
    right = int(nz[:, 1].max().item()) + 1
    rect = Rect(top=align_down(top), left=align_down(left), height=align_up(bottom - top), width=align_up(right - left))
    rect = crop_or_pad_rect(rect, CANVAS_HW, min_hw=min_hw, max_hw=max_hw)
    return rect.clamp_within(CANVAS_HW)


def gaussian_weight_map(size_hw: tuple[int, int], sigma_scale: float = 0.20) -> torch.Tensor:
    h, w = size_hw
    yy = torch.linspace(-1.0, 1.0, h)
    xx = torch.linspace(-1.0, 1.0, w)
    yv, xv = torch.meshgrid(yy, xx, indexing="ij")
    sigma = sigma_scale
    weight = torch.exp(-(xv.pow(2) + yv.pow(2)) / (2 * sigma * sigma))
    return weight.float()


def export_canvas_to_1080p(canvas_video: torch.Tensor) -> torch.Tensor:
    h, w = canvas_video.shape[-2:]
    if (h, w) != CANVAS_HW:
        raise ValueError(f"Expected internal canvas {CANVAS_HW}, got {(h, w)}")
    trim_top = (CANVAS_HW[0] - CANVAS_EXPORT_HW[0]) // 2
    return canvas_video[:, :, trim_top:trim_top + CANVAS_EXPORT_HW[0], :]


def export_canvas(canvas_video: torch.Tensor, final_hw: tuple[int, int]) -> torch.Tensor:
    if final_hw == CANVAS_HW:
        return canvas_video
    if final_hw == CANVAS_EXPORT_HW:
        return export_canvas_to_1080p(canvas_video)
    raise ValueError(f"Unsupported final export size {final_hw}; supported: {CANVAS_HW} or {CANVAS_EXPORT_HW}.")


def read_caption_from_txt(video_path: str | os.PathLike[str]) -> str:
    txt_path = Path(video_path).with_suffix(".txt")
    if txt_path.exists():
        text = txt_path.read_text(encoding="utf-8").strip()
        if text:
            return text
    return "A coherent natural video continuation around the visible center patch."


def write_json(data: dict, path: str | os.PathLike[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
