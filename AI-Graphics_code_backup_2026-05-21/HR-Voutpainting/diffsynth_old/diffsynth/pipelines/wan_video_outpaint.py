"""Wan 비디오 outpainting 파이프라인 확장을 위한 작업 특화 모듈.

이 파일은 기존 scaffold 주석을 유지하면서,
현재까지 구현된 `wan_video_dit.py` / `wan_video_outpaint_layout.py` 와 실제로
연결되는 v1 outpaint helper들을 한 곳에 모아 둔다.

핵심 역할
---------
1. `OutpaintSampleBuilder`
   - raw 81-frame clip 또는 더 긴 raw clip에서 target/anchor geometry를 만든다.
2. `ConditionLatentBuilder`
   - target/condition/mask 를 Wan latent 계약으로 바꾼다.
3. `model_fn_wan_video_outpaint`
   - token-wise timestep map과 layout_dit_input을 Wan DiT block까지 운반한다.
4. `FlowMatchOutpaintLoss`
   - known region latent composition + unknown-only masked MSE를 적용한다.
5. `RoundTileInferenceHelper`
   - round/tile inference에서 필요한 fit-inside / tile merge / reclamp helper를 제공한다.
6. `WanVideoOutpaintPipeline`
   - stock Wan 자산(tokenizer / text encoder / VAE / DiT)을 재사용하면서,
     위 helper들을 task-specific wrapper로 묶는다.

설계 노트
---------
- v1 목표는 MainPLAN이 강조한 **single-path correctness** 다.
- stock `WanVideoPipeline` 전체를 복제하지 않고,
  outpaint에 꼭 필요한 helper와 custom model_fn만 이 파일에서 추가한다.
- 고급 분기(VACE / VAP / USP / LongCat / sliding window 최적화)는 일부러 제외하거나
  명시적으로 NotImplemented 처리하여 failure source를 줄인다.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from einops import rearrange

from ..core.device.npu_compatible_device import get_device_type
from ..core.gradient import gradient_checkpoint_forward
from ..diffusion.base_pipeline import BasePipeline
from ..diffusion.flow_match import FlowMatchScheduler
from ..models.wan_video_dit import WanModel, sinusoidal_embedding_1d
from ..models.wan_video_outpaint_layout import LayoutEncoderV1, ParallelLayoutAttention, RREEncoder
from .wan_video_outpaint_geometry import (
    DEFAULT_OUTPAINT_GEOMETRY,
    GEOMETRY_AUTHORITY_PATH,
    RELATIVE_POSITION_MODE_ANCHOR_TOP_LEFT,
)


TensorLikeVideo = Union[torch.Tensor, Sequence[Image.Image]]
TensorMapping = Mapping[str, Any]


@dataclass(frozen=True)
class WindowRect:
    """16-grid aligned target/anchor/tile window 표현용 간단한 rectangle."""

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


def _round_down_to_multiple(value: int, divisor: int) -> int:
    return (value // divisor) * divisor


def _round_up_to_multiple(value: int, divisor: int) -> int:
    return int(math.ceil(value / divisor) * divisor)


def _aligned_max_origin(working_limit: int, target_size: int, alignment: int) -> int:
    return _round_down_to_multiple(max(0, working_limit - target_size), alignment)


def _nearest_feasible_aligned_centered_origin(
    *,
    anchor_start: int,
    anchor_size: int,
    target_size: int,
    working_limit: int,
    alignment: int,
) -> int:
    true_centered_origin = float(anchor_start) + float(anchor_size - target_size) / 2.0
    max_origin = _aligned_max_origin(working_limit, target_size, alignment)
    best_origin: Optional[int] = None
    best_key: Optional[Tuple[float, int]] = None
    for origin in range(0, max_origin + 1, alignment):
        key = (abs(float(origin) - true_centered_origin), origin)
        if best_key is None or key < best_key:
            best_origin = int(origin)
            best_key = key
    if best_origin is None:
        raise ValueError(
            "Failed to enumerate any feasible aligned centered origin. "
            f"working_limit={working_limit}, target_size={target_size}, alignment={alignment}"
        )
    return int(best_origin)


def _direction_sign_from_centers(target_rect: "WindowRect", anchor_rect: "WindowRect") -> Tuple[int, int]:
    anchor_center_y = anchor_rect.top + anchor_rect.height / 2.0
    anchor_center_x = anchor_rect.left + anchor_rect.width / 2.0
    target_center_y = target_rect.top + target_rect.height / 2.0
    target_center_x = target_rect.left + target_rect.width / 2.0
    sign_y = -1 if target_center_y < anchor_center_y else 1 if target_center_y > anchor_center_y else 0
    sign_x = -1 if target_center_x < anchor_center_x else 1 if target_center_x > anchor_center_x else 0
    return int(sign_y), int(sign_x)


def _is_image_sequence(video: TensorLikeVideo) -> bool:
    return isinstance(video, Sequence) and len(video) > 0 and isinstance(video[0], Image.Image)


def _image_to_uint8_tensor(image: Image.Image) -> torch.Tensor:
    tensor = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
    tensor = tensor.view(image.size[1], image.size[0], len(image.getbands()))
    return rearrange(tensor, "h w c -> c h w").contiguous()


def _image_to_tensor(image: Image.Image) -> torch.Tensor:
    # PIL frame -> torch tensor 경로는 dataset/operator 단계에서도 자주 재사용될 수 있으므로,
    # deprecated TypedStorage 경고 없이 바로 버퍼를 읽는 쪽으로 단순화한다.
    tensor = _image_to_uint8_tensor(image).to(torch.float32)
    tensor = tensor / 127.5 - 1.0
    return tensor


def _canonicalize_video_tensor_layout(video: torch.Tensor) -> torch.Tensor:
    tensor = video.detach()
    if tensor.ndim != 4:
        raise ValueError(f"Expected 4D video tensor, got shape={tuple(tensor.shape)}")

    # 허용하는 텐서 포맷:
    # - [C, T, H, W]
    # - [T, C, H, W]
    # - [T, H, W, C]
    if tensor.shape[0] in (1, 3):
        canonical = tensor
    elif tensor.shape[1] in (1, 3):
        canonical = rearrange(tensor, "t c h w -> c t h w")
    elif tensor.shape[-1] in (1, 3):
        canonical = rearrange(tensor, "t h w c -> c t h w")
    else:
        raise ValueError(
            "Unsupported tensor layout. Expected [C,T,H,W], [T,C,H,W], or [T,H,W,C] with channel size 1 or 3."
        )
    return canonical.contiguous()


def _normalize_video_tensor(video: TensorLikeVideo) -> torch.Tensor:
    """여러 입력 형식을 canonical `[C, T, H, W]` float32 `[-1, 1]` 로 맞춘다."""
    if _is_image_sequence(video):
        frames = [_image_to_tensor(frame) for frame in video]
        return torch.stack(frames, dim=1).contiguous()

    if not isinstance(video, torch.Tensor):
        raise TypeError("video must be a torch.Tensor or a non-empty list of PIL.Image frames.")

    tensor = _canonicalize_video_tensor_layout(video)
    tensor = tensor.to(torch.float32)
    if tensor.max() > 1.0 or tensor.min() < -1.0:
        tensor = tensor / 127.5 - 1.0
    elif tensor.min() >= 0.0 and tensor.max() <= 1.0:
        tensor = tensor * 2.0 - 1.0
    return tensor.contiguous()


def _normalize_video_uint8_tensor(video: TensorLikeVideo) -> torch.Tensor:
    """image sequence/uint8 tensor를 canonical `[C, T, H, W]` uint8 로 맞춘다."""
    if _is_image_sequence(video):
        frames = [_image_to_uint8_tensor(frame) for frame in video]
        return torch.stack(frames, dim=1).contiguous()

    if not isinstance(video, torch.Tensor):
        raise TypeError("video must be a torch.Tensor or a non-empty list of PIL.Image frames.")
    tensor = _canonicalize_video_tensor_layout(video)
    if tensor.dtype != torch.uint8:
        raise TypeError(f"Expected uint8 tensor for uint8 normalization path, got dtype={tensor.dtype}.")
    return tensor


def _uint8_video_to_normalized_float(video: torch.Tensor) -> torch.Tensor:
    if video.dtype != torch.uint8:
        raise TypeError(f"_uint8_video_to_normalized_float expects uint8 input, got {video.dtype}.")
    return (video.to(torch.float32) / 127.5 - 1.0).contiguous()


def _ensure_batched_video(video: torch.Tensor) -> torch.Tensor:
    if video.ndim == 4:
        return video.unsqueeze(0)
    if video.ndim == 5:
        return video
    raise ValueError(f"Expected video with shape [C,T,H,W] or [B,C,T,H,W], got {tuple(video.shape)}")


def _ensure_batched_mask(mask: torch.Tensor) -> torch.Tensor:
    if mask.ndim == 4:
        return mask.unsqueeze(0)
    if mask.ndim == 5:
        return mask
    raise ValueError(f"Expected mask with shape [1,T,H,W] or [B,1,T,H,W], got {tuple(mask.shape)}")


def _repeat_batch_tensor(tensor: Optional[torch.Tensor], target_batch: int) -> Optional[torch.Tensor]:
    if tensor is None:
        return None
    if tensor.shape[0] == target_batch:
        return tensor
    if target_batch % tensor.shape[0] != 0:
        raise ValueError(f"Cannot repeat batch {tensor.shape[0]} -> {target_batch} evenly.")
    repeat = target_batch // tensor.shape[0]
    return torch.cat([tensor] * repeat, dim=0)


def _repeat_layout_batch(layout_dit_input: Optional[TensorMapping], target_batch: int) -> Optional[Dict[str, Any]]:
    if layout_dit_input is None:
        return None
    repeated: Dict[str, Any] = {}
    for key, value in layout_dit_input.items():
        if isinstance(value, torch.Tensor) and value.ndim > 0:
            repeated[key] = _repeat_batch_tensor(value, target_batch)
        elif isinstance(value, list) and len(value) > 0 and len(value) != target_batch:
            if target_batch % len(value) != 0:
                raise ValueError(f"Cannot repeat layout meta list length {len(value)} -> {target_batch}.")
            repeated[key] = value * (target_batch // len(value))
        else:
            repeated[key] = value
    return repeated


def _replicate_pad_video_spatial(
    video: torch.Tensor,
    *,
    pad_top: int,
    pad_bottom: int,
    pad_left: int,
    pad_right: int,
) -> torch.Tensor:
    if min(pad_top, pad_bottom, pad_left, pad_right) < 0:
        raise ValueError(
            "replicate padding widths must be non-negative, "
            f"got top/bottom/left/right={(pad_top, pad_bottom, pad_left, pad_right)}."
        )
    if pad_top == 0 and pad_bottom == 0 and pad_left == 0 and pad_right == 0:
        return video.contiguous()
    c, t, _, _ = video.shape
    frames = rearrange(video, "c t h w -> t c h w")
    padded = F.pad(frames, (pad_left, pad_right, pad_top, pad_bottom), mode="replicate")
    return rearrange(padded, "t c h w -> c t h w", c=c, t=t).contiguous()


def _batch_videos_for_vae(video: torch.Tensor) -> List[torch.Tensor]:
    batch = _ensure_batched_video(video)
    return [sample.contiguous() for sample in batch]


def _validate_known_unknown_semantics(condition_mask: torch.Tensor, name: str = "condition_mask") -> None:
    rounded = condition_mask.round()
    if not torch.allclose(condition_mask, rounded, atol=1e-4):
        raise ValueError(f"{name} contains partial values. This usually means 16-pixel alignment was broken.")


def _freeze_module_parameters(module: Optional[Any]) -> None:
    if module is None:
        return
    candidates: List[nn.Module] = []
    if isinstance(module, nn.Module):
        candidates.append(module)
    wrapped_module = getattr(module, "model", None)
    if isinstance(wrapped_module, nn.Module) and wrapped_module is not module:
        candidates.append(wrapped_module)

    seen: set[int] = set()
    for candidate in candidates:
        if id(candidate) in seen:
            continue
        seen.add(id(candidate))
        candidate.eval()
        candidate.requires_grad_(False)
        for parameter in candidate.parameters():
            parameter.grad = None


class WanVideoOutpaintPipeline(BasePipeline):
    """stock Wan 자산을 재사용하는 task-specific outpaint wrapper.

    이 클래스는 stock `WanVideoPipeline` 전체 흐름을 다시 복제하지 않는다.
    대신 training / inference 준비에 필요한 helper와 custom model_fn owner 역할만 맡는다.
    """

    def __init__(
        self,
        device=get_device_type(),
        torch_dtype: torch.dtype = torch.bfloat16,
        target_height: int = DEFAULT_OUTPAINT_GEOMETRY.tile_size_hw[0],
        target_width: int = DEFAULT_OUTPAINT_GEOMETRY.tile_size_hw[1],
        num_frames: int = 81,
        window_alignment: int = DEFAULT_OUTPAINT_GEOMETRY.window_alignment,
        working_height: int = DEFAULT_OUTPAINT_GEOMETRY.internal_canvas_size_hw[0],
        working_width: int = DEFAULT_OUTPAINT_GEOMETRY.internal_canvas_size_hw[1],
        dynamic_anchor_size: bool = DEFAULT_OUTPAINT_GEOMETRY.dynamic_anchor_size,
        anchor_size: Tuple[int, int, int, int] = DEFAULT_OUTPAINT_GEOMETRY.anchor_size,
        overlap_ratio: Tuple[float, float, float, float] = DEFAULT_OUTPAINT_GEOMETRY.overlap_ratio,
        tile_overlap: int = DEFAULT_OUTPAINT_GEOMETRY.tile_overlap,
        relative_position_mode: str = DEFAULT_OUTPAINT_GEOMETRY.relative_position_mode,
    ):
        super().__init__(
            device=device,
            torch_dtype=torch_dtype,
            height_division_factor=16,
            width_division_factor=16,
            time_division_factor=4,
            time_division_remainder=1,
        )
        self.scheduler = FlowMatchScheduler("Wan")
        # training loss가 바로 timesteps / training_weight를 참조하므로,
        # v1 outpaint wrapper는 기본 training 스케줄을 즉시 준비해 둔다.
        # (inference 쪽에서는 이후 set_timesteps(...)로 자유롭게 덮어써도 된다.)
        self.scheduler.set_timesteps(
            num_inference_steps=self.scheduler.num_train_timesteps,
            training=True,
        )
        self.tokenizer = None
        self.text_encoder = None
        self.dit: Optional[WanModel] = None
        self.vae = None
        self.motion_controller = None
        # stock Wan과 동일하게 motion_controller를 함께 운반하되,
        # outpaint v1에서 사용하지 않는 다른 고급 분기는 일부러 제외한다.
        self.in_iteration_models = ("dit", "motion_controller")
        self.model_fn = model_fn_wan_video_outpaint

        self.geometry_authority = GEOMETRY_AUTHORITY_PATH
        self.anchor_policy = str(DEFAULT_OUTPAINT_GEOMETRY.anchor_policy)
        self.target_height = int(target_height)
        self.target_width = int(target_width)
        self.num_frames = int(num_frames)
        self.window_alignment = int(window_alignment)
        self.working_height = int(working_height)
        self.working_width = int(working_width)
        self.dynamic_anchor_size = bool(dynamic_anchor_size)
        self.anchor_size = tuple(int(value) for value in anchor_size)
        self.overlap_ratio = tuple(float(value) for value in overlap_ratio)
        self.tile_overlap = int(tile_overlap)
        self.relative_position_mode = str(relative_position_mode)
        if self.relative_position_mode != RELATIVE_POSITION_MODE_ANCHOR_TOP_LEFT:
            raise ValueError(
                f"WanVideoOutpaintPipeline only supports relative_position_mode="
                f"{RELATIVE_POSITION_MODE_ANCHOR_TOP_LEFT!r}, got {self.relative_position_mode!r}."
            )

        self.sample_builder = OutpaintSampleBuilder(
            target_height=self.target_height,
            target_width=self.target_width,
            num_frames=self.num_frames,
            window_alignment=self.window_alignment,
            working_height=self.working_height,
            working_width=self.working_width,
            dynamic_anchor_size=self.dynamic_anchor_size,
            anchor_size=self.anchor_size,
            overlap_ratio=self.overlap_ratio,
            minimum_overlap_hw=(self.tile_overlap, self.tile_overlap),
            relative_position_mode=self.relative_position_mode,
            export_height=DEFAULT_OUTPAINT_GEOMETRY.export_size_hw[0],
            export_width=DEFAULT_OUTPAINT_GEOMETRY.export_size_hw[1],
            export_crop_rule=DEFAULT_OUTPAINT_GEOMETRY.export_crop.to_dict(),
            geometry_authority=self.geometry_authority,
            anchor_policy=DEFAULT_OUTPAINT_GEOMETRY.anchor_policy,
        )
        self.condition_builder: Optional[ConditionLatentBuilder] = None
        self.layout_encoder: Optional[LayoutEncoderV1] = None
        self.rre_encoder: Optional[RREEncoder] = None
        self.loss_helper = FlowMatchOutpaintLoss()
        self.round_tile_helper = RoundTileInferenceHelper(
            tile_height=self.target_height,
            tile_width=self.target_width,
            window_alignment=self.window_alignment,
            default_overlap=self.tile_overlap,
        )
        self.apply_runtime_geometry(
            target_height=self.target_height,
            target_width=self.target_width,
            num_frames=self.num_frames,
            working_height=self.working_height,
            working_width=self.working_width,
            dynamic_anchor_size=self.dynamic_anchor_size,
            anchor_size=self.anchor_size,
            overlap_ratio=self.overlap_ratio,
            tile_overlap=self.tile_overlap,
            relative_position_mode=self.relative_position_mode,
        )

    def apply_runtime_geometry(
        self,
        *,
        target_height: Optional[int] = None,
        target_width: Optional[int] = None,
        num_frames: Optional[int] = None,
        working_height: Optional[int] = None,
        working_width: Optional[int] = None,
        dynamic_anchor_size: Optional[bool] = None,
        anchor_size: Optional[Tuple[int, int, int, int]] = None,
        overlap_ratio: Optional[Tuple[float, float, float, float]] = None,
        tile_overlap: Optional[int] = None,
        relative_position_mode: Optional[str] = None,
    ) -> None:
        if target_height is not None:
            self.target_height = int(target_height)
        if target_width is not None:
            self.target_width = int(target_width)
        if num_frames is not None:
            self.num_frames = int(num_frames)
        if working_height is not None:
            self.working_height = int(working_height)
        if working_width is not None:
            self.working_width = int(working_width)
        if dynamic_anchor_size is not None:
            self.dynamic_anchor_size = bool(dynamic_anchor_size)
        if anchor_size is not None:
            self.anchor_size = tuple(int(value) for value in anchor_size)
        if overlap_ratio is not None:
            self.overlap_ratio = tuple(float(value) for value in overlap_ratio)
        if tile_overlap is not None:
            self.tile_overlap = int(tile_overlap)
        if relative_position_mode is not None:
            self.relative_position_mode = str(relative_position_mode)
        if self.relative_position_mode != RELATIVE_POSITION_MODE_ANCHOR_TOP_LEFT:
            raise ValueError(
                f"WanVideoOutpaintPipeline only supports relative_position_mode="
                f"{RELATIVE_POSITION_MODE_ANCHOR_TOP_LEFT!r}, got {self.relative_position_mode!r}."
            )

        self.sample_builder.target_height = int(self.target_height)
        self.sample_builder.target_width = int(self.target_width)
        self.sample_builder.num_frames = int(self.num_frames)
        self.sample_builder.window_alignment = int(self.window_alignment)
        self.sample_builder.working_height = int(self.working_height)
        self.sample_builder.working_width = int(self.working_width)
        self.sample_builder.dynamic_anchor_size = bool(self.dynamic_anchor_size)
        self.sample_builder.anchor_size = tuple(int(value) for value in self.anchor_size)
        self.sample_builder.overlap_ratio = tuple(float(value) for value in self.overlap_ratio)
        self.sample_builder.minimum_overlap_hw = (int(self.tile_overlap), int(self.tile_overlap))
        if self.sample_builder.minimum_overlap_hw[0] > self.sample_builder.target_height or self.sample_builder.minimum_overlap_hw[1] > self.sample_builder.target_width:
            raise ValueError(
                "minimum_overlap_hw must stay smaller than or equal to the target tile size after runtime geometry updates. "
                f"minimum_overlap_hw={self.sample_builder.minimum_overlap_hw}, "
                f"target_size={(self.sample_builder.target_height, self.sample_builder.target_width)}"
            )
        if (
            self.sample_builder.minimum_overlap_hw[0] % self.sample_builder.window_alignment != 0
            or self.sample_builder.minimum_overlap_hw[1] % self.sample_builder.window_alignment != 0
        ):
            raise ValueError(
                "minimum_overlap_hw must stay aligned after runtime geometry updates. "
                f"minimum_overlap_hw={self.sample_builder.minimum_overlap_hw}, "
                f"window_alignment={self.sample_builder.window_alignment}"
            )
        self.sample_builder.relative_position_mode = str(self.relative_position_mode)
        self.sample_builder.export_height = int(DEFAULT_OUTPAINT_GEOMETRY.export_size_hw[0])
        self.sample_builder.export_width = int(DEFAULT_OUTPAINT_GEOMETRY.export_size_hw[1])
        self.sample_builder.export_crop_rule = dict(DEFAULT_OUTPAINT_GEOMETRY.export_crop.to_dict())
        self.sample_builder.geometry_authority = self.geometry_authority
        self.sample_builder.anchor_policy = str(DEFAULT_OUTPAINT_GEOMETRY.anchor_policy)

        self.round_tile_helper.tile_height = int(self.target_height)
        self.round_tile_helper.tile_width = int(self.target_width)
        self.round_tile_helper.window_alignment = int(self.window_alignment)
        self.round_tile_helper.default_overlap = int(self.tile_overlap)

    @staticmethod
    def normalize_csv_row_aliases(row: Mapping[str, Any]) -> Dict[str, Any]:
        """`video_path|video`, `caption|prompt` alias를 canonical key로 통일한다."""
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

    @classmethod
    def from_pretrained(cls, *args, enable_layout_attn: bool = True, **kwargs) -> "WanVideoOutpaintPipeline":
        """stock Wan loader를 재사용한 뒤 outpaint helper를 덧붙인다.

        `model_configs.py` 가 아직 outpaint variant를 직접 만들지 않았더라도,
        `enable_layout_attn=True` 이면 런타임에서 block마다 layout branch를 붙일 수 있게 한다.
        """
        from .wan_video import WanVideoPipeline  # lazy import: stock loader는 실제 필요 시에만 불러온다.

        stock_pipe = WanVideoPipeline.from_pretrained(*args, **kwargs)
        pipe = cls(device=stock_pipe.device, torch_dtype=stock_pipe.torch_dtype)
        pipe.attach_stock_components(stock_pipe, enable_layout_attn=enable_layout_attn)
        return pipe

    def attach_stock_components(self, stock_pipe: Any, enable_layout_attn: bool = True) -> None:
        self.tokenizer = getattr(stock_pipe, "tokenizer", None)
        self.text_encoder = getattr(stock_pipe, "text_encoder", None)
        self.vae = getattr(stock_pipe, "vae", None)
        self.dit = getattr(stock_pipe, "dit", None)
        self.motion_controller = getattr(stock_pipe, "motion_controller", None)
        self.vram_management_enabled = getattr(stock_pipe, "vram_management_enabled", False)
        self.height_division_factor = getattr(stock_pipe, "height_division_factor", self.height_division_factor)
        self.width_division_factor = getattr(stock_pipe, "width_division_factor", self.width_division_factor)
        self.time_division_factor = getattr(stock_pipe, "time_division_factor", self.time_division_factor)
        self.time_division_remainder = getattr(stock_pipe, "time_division_remainder", self.time_division_remainder)
        _freeze_module_parameters(self.text_encoder)
        _freeze_module_parameters(self.vae)
        _freeze_module_parameters(self.motion_controller)
        if self.dit is not None and enable_layout_attn:
            self._enable_layout_branch_on_dit(self.dit)
        self._refresh_outpaint_modules()

    def _refresh_outpaint_modules(self) -> None:
        dim = int(getattr(self.dit, "dim", 1536))
        if self.layout_encoder is None or getattr(self.layout_encoder, "dim", dim) != dim:
            self.layout_encoder = LayoutEncoderV1(dim=dim).to(device=self.device, dtype=self.torch_dtype)
        if self.rre_encoder is None or getattr(self.rre_encoder, "dim", dim) != dim:
            self.rre_encoder = RREEncoder(dim=dim).to(device=self.device, dtype=self.torch_dtype)
        if self.vae is not None:
            self.condition_builder = ConditionLatentBuilder(
                vae=self.vae,
                device=self.device,
                torch_dtype=self.torch_dtype,
            )

    def _enable_layout_branch_on_dit(self, dit: WanModel) -> None:
        """stock loader가 layout branch=False 로 만든 DiT에도 런타임에서 branch를 붙인다."""
        for block in dit.blocks:
            block.enable_layout_attn = True
            if getattr(block, "layout_attn", None) is None:
                ref_param = block.modulation
                block.layout_attn = ParallelLayoutAttention(
                    dim=block.dim,
                    num_heads=block.num_heads,
                    eps=1e-6,
                ).to(device=ref_param.device, dtype=ref_param.dtype)
                block.layout_alpha = nn.Parameter(torch.zeros(1, device=ref_param.device, dtype=ref_param.dtype))

    def encode_prompt(self, prompt: Union[str, Sequence[str]]) -> torch.Tensor:
        if self.tokenizer is None or self.text_encoder is None:
            raise RuntimeError("tokenizer/text_encoder is not attached. Call from_pretrained() or attach_stock_components().")
        ids, mask = self.tokenizer(prompt, return_mask=True, add_special_tokens=True)
        ids = ids.to(self.device)
        mask = mask.to(self.device)
        seq_lens = mask.gt(0).sum(dim=1).long()
        with torch.no_grad():
            prompt_emb = self.text_encoder(ids, mask)
            for batch_id, seq_len in enumerate(seq_lens):
                prompt_emb[batch_id, seq_len:] = 0
            prompt_emb = prompt_emb.to(dtype=self.torch_dtype, device=self.device)
        return prompt_emb.detach()

    def build_layout_dit_input(
        self,
        anchor_video: Optional[torch.Tensor] = None,
        anchor_latents: Optional[torch.Tensor] = None,
        relative_position: Optional[torch.Tensor] = None,
        condition_mask_tokens: Optional[torch.Tensor] = None,
        sample_meta: Optional[Any] = None,
    ) -> Dict[str, Any]:
        if self.layout_encoder is None or self.rre_encoder is None:
            self._refresh_outpaint_modules()
        if self.layout_encoder is None or self.rre_encoder is None:
            raise RuntimeError("layout modules are not initialized.")
        if relative_position is None:
            raise ValueError("relative_position is required to build layout_dit_input.")

        if isinstance(sample_meta, dict):
            meta = [sample_meta]
        else:
            meta = sample_meta

        if anchor_latents is not None:
            anchor_latents = anchor_latents.to(device=self.device, dtype=self.torch_dtype)

        layout_out = self.layout_encoder(
            anchor_video=anchor_video,
            anchor_latents=anchor_latents,
            vae_encoder=self.vae,
            return_dict=True,
        )
        if relative_position.ndim == 1:
            relative_position = relative_position.unsqueeze(0)
        relative_position = relative_position.to(device=self.device, dtype=self.torch_dtype)
        relative_position_emb = self.rre_encoder(relative_position)
        return {
            "layout_tokens": layout_out["layout_tokens"],
            "relative_position": relative_position,
            "relative_position_emb": relative_position_emb,
            "condition_mask_tokens": condition_mask_tokens,
            "meta": meta,
        }

    def prepare_training_inputs(
        self,
        raw_video: TensorLikeVideo,
        prompt: Union[str, Sequence[str]],
        sample_seed: Optional[int] = None,
        sample_index: Optional[int] = None,
        timestep: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """raw clip -> canonical payload -> latent conditioning -> layout transport 까지 한 번에 묶는다."""
        if self.condition_builder is None:
            self._refresh_outpaint_modules()
        if self.condition_builder is None:
            raise RuntimeError("ConditionLatentBuilder is unavailable because VAE is not attached.")

        sample = self.sample_builder.build(raw_video, sample_seed=sample_seed, sample_index=sample_index)
        batched_sample = {
            key: value.unsqueeze(0) if isinstance(value, torch.Tensor) and value.ndim in (1, 4) else value
            for key, value in sample.items()
        }
        latent_outputs = self.condition_builder.build(
            target_video=batched_sample["target_video"],
            condition_video=batched_sample["condition_video"],
            condition_mask_video=batched_sample["condition_mask_video"],
            timestep=timestep,
        )
        context = self.encode_prompt(prompt)
        layout_dit_input = self.build_layout_dit_input(
            anchor_video=batched_sample["anchor_video"],
            relative_position=batched_sample["relative_position"],
            condition_mask_tokens=latent_outputs["condition_mask_tokens"],
            sample_meta=sample["sample_meta"],
        )
        return {
            **batched_sample,
            **latent_outputs,
            "prompt": prompt,
            "context": context,
            "layout_dit_input": layout_dit_input,
        }

    def predict_noise(
        self,
        *,
        latents: torch.Tensor,
        context: torch.Tensor,
        timestep: torch.Tensor,
        layout_dit_input: Optional[TensorMapping] = None,
        condition_mask_tokens: Optional[torch.Tensor] = None,
        token_timestep_map: Optional[torch.Tensor] = None,
        use_gradient_checkpointing: bool = False,
        use_gradient_checkpointing_offload: bool = False,
        **kwargs,
    ) -> torch.Tensor:
        if self.dit is None:
            raise RuntimeError("dit is not attached. Call from_pretrained() or attach_stock_components().")
        models = {name: getattr(self, name) for name in self.in_iteration_models}
        return self.model_fn(
            **models,
            latents=latents,
            context=context,
            timestep=timestep,
            layout_dit_input=layout_dit_input,
            condition_mask_tokens=condition_mask_tokens,
            token_timestep_map=token_timestep_map,
            use_gradient_checkpointing=use_gradient_checkpointing,
            use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
            **kwargs,
        )

    def compute_training_loss(self, **inputs) -> torch.Tensor:
        return self.loss_helper(self, **inputs)


class OutpaintSampleBuilder:
    """training/inference 공용 spatial geometry builder.

    현재 production 경로는 단일 1080p export contract를 기준으로,
    - exact temporal clip 추출
    - canonical internal canvas 기준 no-resize working clip 준비 (1080x1920 -> replicate pad -> 1088x1920)
    - centered dynamic anchor + 512x512 target 샘플링
    - 16px alignment + known/unknown mask semantics
    을 한 곳에서 책임진다.
    """

    def __init__(
        self,
        target_height: int = DEFAULT_OUTPAINT_GEOMETRY.tile_size_hw[0],
        target_width: int = DEFAULT_OUTPAINT_GEOMETRY.tile_size_hw[1],
        num_frames: int = 81,
        window_alignment: int = DEFAULT_OUTPAINT_GEOMETRY.window_alignment,
        max_anchor_sampling_trials: int = 256,
        working_height: int = DEFAULT_OUTPAINT_GEOMETRY.internal_canvas_size_hw[0],
        working_width: int = DEFAULT_OUTPAINT_GEOMETRY.internal_canvas_size_hw[1],
        dynamic_anchor_size: bool = DEFAULT_OUTPAINT_GEOMETRY.dynamic_anchor_size,
        anchor_size: Tuple[int, int, int, int] = DEFAULT_OUTPAINT_GEOMETRY.anchor_size,
        overlap_ratio: Tuple[float, float, float, float] = DEFAULT_OUTPAINT_GEOMETRY.overlap_ratio,
        minimum_overlap_hw: Tuple[int, int] = (
            DEFAULT_OUTPAINT_GEOMETRY.tile_overlap,
            DEFAULT_OUTPAINT_GEOMETRY.tile_overlap,
        ),
        relative_position_mode: str = DEFAULT_OUTPAINT_GEOMETRY.relative_position_mode,
        export_height: int = DEFAULT_OUTPAINT_GEOMETRY.export_size_hw[0],
        export_width: int = DEFAULT_OUTPAINT_GEOMETRY.export_size_hw[1],
        export_crop_rule: Optional[Dict[str, int]] = None,
        geometry_authority: str = GEOMETRY_AUTHORITY_PATH,
        anchor_policy: str = DEFAULT_OUTPAINT_GEOMETRY.anchor_policy,
    ):
        self.target_height = int(target_height)
        self.target_width = int(target_width)
        self.num_frames = int(num_frames)
        self.window_alignment = int(window_alignment)
        self.max_anchor_sampling_trials = int(max_anchor_sampling_trials)
        self.working_height = int(working_height)
        self.working_width = int(working_width)
        self.dynamic_anchor_size = bool(dynamic_anchor_size)
        self.anchor_size = tuple(int(value) for value in anchor_size)
        self.overlap_ratio = tuple(float(value) for value in overlap_ratio)
        if len(minimum_overlap_hw) != 2:
            raise ValueError(f"minimum_overlap_hw must have length 2, got {minimum_overlap_hw!r}.")
        self.minimum_overlap_hw = (int(minimum_overlap_hw[0]), int(minimum_overlap_hw[1]))
        self.relative_position_mode = str(relative_position_mode)
        self.export_height = int(export_height)
        self.export_width = int(export_width)
        self.export_crop_rule = dict(export_crop_rule or DEFAULT_OUTPAINT_GEOMETRY.export_crop.to_dict())
        self.geometry_authority = str(geometry_authority)
        self.anchor_policy = str(anchor_policy)
        if self.minimum_overlap_hw[0] < 0 or self.minimum_overlap_hw[1] < 0:
            raise ValueError(f"minimum_overlap_hw must be non-negative, got {self.minimum_overlap_hw!r}.")
        if self.minimum_overlap_hw[0] > self.target_height or self.minimum_overlap_hw[1] > self.target_width:
            raise ValueError(
                "minimum_overlap_hw must stay smaller than or equal to the target tile size. "
                f"minimum_overlap_hw={self.minimum_overlap_hw}, target_size={(self.target_height, self.target_width)}"
            )
        if self.minimum_overlap_hw[0] % self.window_alignment != 0 or self.minimum_overlap_hw[1] % self.window_alignment != 0:
            raise ValueError(
                "minimum_overlap_hw must stay aligned to the configured window_alignment. "
                f"minimum_overlap_hw={self.minimum_overlap_hw}, window_alignment={self.window_alignment}"
            )
        if self.relative_position_mode != RELATIVE_POSITION_MODE_ANCHOR_TOP_LEFT:
            raise ValueError(
                f"OutpaintSampleBuilder only supports relative_position_mode="
                f"{RELATIVE_POSITION_MODE_ANCHOR_TOP_LEFT!r}, got {self.relative_position_mode!r}."
            )

    def geometry_contract_metadata(self) -> Dict[str, Any]:
        metadata = dict(DEFAULT_OUTPAINT_GEOMETRY.to_metadata())
        metadata.update(
            {
                "geometry_authority": self.geometry_authority,
                "internal_canvas_size_hw": [int(self.working_height), int(self.working_width)],
                "export_size_hw": [int(self.export_height), int(self.export_width)],
                "export_crop_rule": dict(self.export_crop_rule),
                "tile_size_hw": [int(self.target_height), int(self.target_width)],
                "dynamic_anchor_size": bool(self.dynamic_anchor_size),
                "anchor_size": [int(value) for value in self.anchor_size],
                "anchor_size_range_hw": [int(value) for value in self.anchor_size],
                "overlap_ratio": [float(value) for value in self.overlap_ratio],
                "overlap_ratio_range_hw": [float(value) for value in self.overlap_ratio],
                "minimum_overlap_hw": [int(self.minimum_overlap_hw[0]), int(self.minimum_overlap_hw[1])],
                "relative_position_mode": self.relative_position_mode,
                "anchor_policy": self.anchor_policy,
            }
        )
        return metadata

    def _sample_temporal_clip(self, video: torch.Tensor, rng: random.Random) -> Tuple[torch.Tensor, int]:
        total_frames = int(video.shape[1])
        if total_frames < self.num_frames:
            raise ValueError(
                f"Clip length {total_frames} is shorter than required num_frames={self.num_frames}. v1 does not pad."
            )
        if total_frames == self.num_frames:
            return video, 0
        clip_start = rng.randint(0, total_frames - self.num_frames)
        return video[:, clip_start: clip_start + self.num_frames], clip_start

    def _validate_rect(
        self,
        rect: WindowRect,
        working_h: int,
        working_w: int,
        *,
        expected_size: Optional[Tuple[int, int]] = None,
        name: str = "window",
    ) -> None:
        if rect.top % self.window_alignment != 0 or rect.left % self.window_alignment != 0:
            raise ValueError(f"{name} top/left must stay aligned to the configured 16px grid.")
        if rect.top < 0 or rect.left < 0 or rect.bottom > working_h or rect.right > working_w:
            raise ValueError(f"{name} {rect} is out of bounds for working frame {working_h}x{working_w}.")
        if expected_size is not None and (rect.height != expected_size[0] or rect.width != expected_size[1]):
            raise ValueError(
                f"{name} must keep size {expected_size[0]}x{expected_size[1]}, got {rect.height}x{rect.width}."
            )

    def sample_anchor_size(self, rng: random.Random) -> Tuple[int, int]:
        min_h, max_h = min(self.anchor_size[0], self.anchor_size[1]), max(self.anchor_size[0], self.anchor_size[1])
        min_w, max_w = min(self.anchor_size[2], self.anchor_size[3]), max(self.anchor_size[2], self.anchor_size[3])
        if self.dynamic_anchor_size:
            anchor_h = int(rng.uniform(min_h, max_h))
            anchor_w = int(rng.uniform(min_w, max_w))
        else:
            anchor_h, anchor_w = max_h, max_w
        anchor_h = max(self.target_height, _round_down_to_multiple(anchor_h, self.window_alignment))
        anchor_w = max(self.target_width, _round_down_to_multiple(anchor_w, self.window_alignment))
        return int(anchor_h), int(anchor_w)

    def _prepare_working_clip(self, clip: torch.Tensor) -> Dict[str, Any]:
        original_h, original_w = int(clip.shape[-2]), int(clip.shape[-1])
        if (original_h, original_w) == (self.working_height, self.working_width):
            working_clip = clip.contiguous()
            pad_top = pad_bottom = pad_left = pad_right = 0
            transform = "identity_internal_canvas"
            padding_mode = "none"
        else:
            if (original_h, original_w) != (self.export_height, self.export_width):
                raise ValueError(
                    "Training working-clip preparation no longer resizes raw clips. "
                    "Expected spatial size to match either the export canvas or the internal canvas. "
                    f"got {(original_h, original_w)}, "
                    f"export={(self.export_height, self.export_width)}, "
                    f"internal={(self.working_height, self.working_width)}."
                )
            total_pad_h = self.working_height - original_h
            total_pad_w = self.working_width - original_w
            if total_pad_h < 0 or total_pad_w < 0:
                raise ValueError(
                    "Internal working canvas must be greater than or equal to the export canvas when using padding. "
                    f"got export={(original_h, original_w)}, internal={(self.working_height, self.working_width)}."
                )
            pad_top = total_pad_h // 2
            pad_bottom = total_pad_h - pad_top
            pad_left = total_pad_w // 2
            pad_right = total_pad_w - pad_left
            working_clip = _replicate_pad_video_spatial(
                clip,
                pad_top=pad_top,
                pad_bottom=pad_bottom,
                pad_left=pad_left,
                pad_right=pad_right,
            )
            transform = "replicate_pad_to_internal_canvas"
            padding_mode = "replicate"
        if int(working_clip.shape[-2]) != self.working_height or int(working_clip.shape[-1]) != self.working_width:
            raise AssertionError(
                "Working clip preparation drifted from the configured internal canvas. "
                f"got {tuple(working_clip.shape[-2:])}, expected {(self.working_height, self.working_width)}."
            )
        return {
            "video": working_clip,
            "original_size_hw": [original_h, original_w],
            "source_size_before_working_pad_hw": [original_h, original_w],
            "final_working_size_hw": [self.working_height, self.working_width],
            "working_pad": {
                "top": int(pad_top),
                "bottom": int(pad_bottom),
                "left": int(pad_left),
                "right": int(pad_right),
            },
            "working_pad_mode": padding_mode,
            "working_transform": transform,
        }

    def _sample_target_window(self, height: int, width: int, rng: random.Random) -> WindowRect:
        if height < self.target_height or width < self.target_width:
            raise ValueError(
                f"Working frame {height}x{width} is smaller than target window {self.target_height}x{self.target_width}."
            )
        max_top = _round_down_to_multiple(height - self.target_height, self.window_alignment)
        max_left = _round_down_to_multiple(width - self.target_width, self.window_alignment)
        top_choices = list(range(0, max_top + 1, self.window_alignment))
        left_choices = list(range(0, max_left + 1, self.window_alignment))
        return WindowRect(top=rng.choice(top_choices), left=rng.choice(left_choices), height=self.target_height, width=self.target_width)

    def _validate_overlap_window(self, overlap: Optional[WindowRect], target_rect: WindowRect) -> WindowRect:
        if overlap is None:
            raise ValueError("target/anchor overlap is empty. v1 requires at least one known overlap region.")
        if overlap.is_full_cover_of(target_rect):
            raise ValueError("target/anchor overlap is full coverage. v1 requires a non-trivial unknown region.")
        min_overlap_h, min_overlap_w = self.minimum_overlap_hw
        if overlap.height < min_overlap_h or overlap.width < min_overlap_w:
            raise ValueError(
                "target/anchor overlap must satisfy the canonical minimum overlap per axis. "
                f"got {overlap.height}x{overlap.width}, required >= {min_overlap_h}x{min_overlap_w}."
            )
        return overlap

    def _sample_centered_anchor_target_rects(
        self,
        clip: torch.Tensor,
        rng: random.Random,
        *,
        anchor_size_override: Optional[Tuple[int, int]] = None,
        preprocess_meta: Dict[str, Any],
    ) -> Tuple[torch.Tensor, WindowRect, WindowRect, Dict[str, Any]]:
        working_h, working_w = int(clip.shape[-2]), int(clip.shape[-1])
        last_error: Optional[str] = None
        for _ in range(self.max_anchor_sampling_trials):
            (
                sampled_clip,
                target_rect,
                anchor_rect,
                trial_meta,
                trial_error,
            ) = self._sample_centered_anchor_target_trial(
                clip,
                rng,
                anchor_size_override=anchor_size_override,
                preprocess_meta=preprocess_meta,
            )
            if trial_error is not None:
                last_error = trial_error
                continue
            assert sampled_clip is not None and target_rect is not None and anchor_rect is not None
            return sampled_clip, target_rect, anchor_rect, trial_meta

        raise RuntimeError(
            f"Failed to sample a valid centered anchor/target pair inside fixed working clip {working_h}x{working_w}. Last error: {last_error or 'unknown'}"
        )

    def _sample_feasible_target_rect_symmetric(
        self,
        *,
        anchor_rect: WindowRect,
        working_h: int,
        working_w: int,
        rng: random.Random,
    ) -> Optional[Tuple[WindowRect, Dict[str, Any]]]:
        min_overlap_h, min_overlap_w = self.minimum_overlap_hw
        max_top = _aligned_max_origin(working_h, self.target_height, self.window_alignment)
        max_left = _aligned_max_origin(working_w, self.target_width, self.window_alignment)

        feasible_tops = [
            top
            for top in range(0, max_top + 1, self.window_alignment)
            if min(anchor_rect.bottom, top + self.target_height) - max(anchor_rect.top, top) >= min_overlap_h
        ]
        feasible_lefts = [
            left
            for left in range(0, max_left + 1, self.window_alignment)
            if min(anchor_rect.right, left + self.target_width) - max(anchor_rect.left, left) >= min_overlap_w
        ]
        if not feasible_tops or not feasible_lefts:
            return None

        bucket_names = (
            "up_left",
            "up_right",
            "down_left",
            "down_right",
            "left_only",
            "right_only",
            "up_only",
            "down_only",
            "center",
        )
        buckets: Dict[str, List[WindowRect]] = {name: [] for name in bucket_names}

        for top in feasible_tops:
            for left in feasible_lefts:
                candidate = WindowRect(top=top, left=left, height=self.target_height, width=self.target_width)
                overlap = candidate.intersect(anchor_rect)
                if overlap is None:
                    continue
                if overlap.is_full_cover_of(candidate):
                    continue
                if overlap.height < min_overlap_h or overlap.width < min_overlap_w:
                    continue
                sign_y, sign_x = _direction_sign_from_centers(candidate, anchor_rect)
                if sign_y < 0 and sign_x < 0:
                    bucket_name = "up_left"
                elif sign_y < 0 and sign_x > 0:
                    bucket_name = "up_right"
                elif sign_y > 0 and sign_x < 0:
                    bucket_name = "down_left"
                elif sign_y > 0 and sign_x > 0:
                    bucket_name = "down_right"
                elif sign_y == 0 and sign_x < 0:
                    bucket_name = "left_only"
                elif sign_y == 0 and sign_x > 0:
                    bucket_name = "right_only"
                elif sign_y < 0 and sign_x == 0:
                    bucket_name = "up_only"
                elif sign_y > 0 and sign_x == 0:
                    bucket_name = "down_only"
                else:
                    bucket_name = "center"
                buckets[bucket_name].append(candidate)

        diagonal_bucket_names = ("up_left", "up_right", "down_left", "down_right")
        non_empty_diagonal = [name for name in diagonal_bucket_names if buckets[name]]
        if non_empty_diagonal:
            chosen_bucket = rng.choice(non_empty_diagonal)
        else:
            fallback_bucket_names = ("left_only", "right_only", "up_only", "down_only", "center")
            non_empty_fallback = [name for name in fallback_bucket_names if buckets[name]]
            if not non_empty_fallback:
                return None
            chosen_bucket = rng.choice(non_empty_fallback)

        chosen_rect = rng.choice(buckets[chosen_bucket])
        bucket_counts = {name: int(len(buckets[name])) for name in bucket_names if buckets[name]}
        return chosen_rect, {
            "direction_bucket": chosen_bucket,
            "direction_bucket_counts": bucket_counts,
            "num_feasible_tops": int(len(feasible_tops)),
            "num_feasible_lefts": int(len(feasible_lefts)),
            "num_feasible_pairs": int(sum(len(bucket) for bucket in buckets.values())),
        }

    def _sample_centered_anchor_target_trial(
        self,
        clip: torch.Tensor,
        rng: random.Random,
        *,
        anchor_size_override: Optional[Tuple[int, int]] = None,
        preprocess_meta: Dict[str, Any],
    ) -> Tuple[
        Optional[torch.Tensor],
        Optional[WindowRect],
        Optional[WindowRect],
        Dict[str, Any],
        Optional[str],
    ]:
        working_h, working_w = int(clip.shape[-2]), int(clip.shape[-1])
        trial_meta = dict(preprocess_meta)
        anchor_height, anchor_width = anchor_size_override or self.sample_anchor_size(rng)
        trial_meta["sampled_anchor_size_hw"] = [int(anchor_height), int(anchor_width)]

        overlap_h = rng.uniform(self.overlap_ratio[0], self.overlap_ratio[1])
        overlap_w = rng.uniform(self.overlap_ratio[2], self.overlap_ratio[3])
        offset_h = _round_up_to_multiple(abs(int(round((1.0 - overlap_h) * self.target_height))), self.window_alignment)
        offset_w = _round_up_to_multiple(abs(int(round((1.0 - overlap_w) * self.target_width))), self.window_alignment)
        trial_meta["sampled_overlap_ratio_hw"] = [float(overlap_h), float(overlap_w)]
        trial_meta["sampled_offset_hw"] = [int(offset_h), int(offset_w)]

        anchor_top = _round_down_to_multiple((working_h - anchor_height) // 2, self.window_alignment)
        anchor_left = _round_down_to_multiple((working_w - anchor_width) // 2, self.window_alignment)
        anchor_rect = WindowRect(top=anchor_top, left=anchor_left, height=anchor_height, width=anchor_width)

        centered_top = _nearest_feasible_aligned_centered_origin(
            anchor_start=anchor_top,
            anchor_size=anchor_height,
            target_size=self.target_height,
            working_limit=working_h,
            alignment=self.window_alignment,
        )
        centered_left = _nearest_feasible_aligned_centered_origin(
            anchor_start=anchor_left,
            anchor_size=anchor_width,
            target_size=self.target_width,
            working_limit=working_w,
            alignment=self.window_alignment,
        )
        trial_meta["centered_origin_hw"] = [int(centered_top), int(centered_left)]
        trial_meta["clamp_event_counts"] = {"top": 0, "bottom": 0, "left": 0, "right": 0}

        target_choice = self._sample_feasible_target_rect_symmetric(
            anchor_rect=anchor_rect,
            working_h=working_h,
            working_w=working_w,
            rng=rng,
        )
        if target_choice is None:
            return None, None, None, trial_meta, "No feasible symmetric target placements satisfy the configured overlap constraints."
        target_rect, feasible_meta = target_choice
        trial_meta.update(feasible_meta)
        sign_y, sign_x = _direction_sign_from_centers(target_rect, anchor_rect)
        trial_meta["sampled_direction_sign_hw"] = [int(sign_y), int(sign_x)]

        try:
            self._validate_rect(anchor_rect, working_h, working_w, name="anchor_window")
            self._validate_rect(
                target_rect,
                working_h,
                working_w,
                expected_size=(self.target_height, self.target_width),
                name="target_window",
            )
        except ValueError as exc:
            return None, None, None, trial_meta, str(exc)

        overlap = target_rect.intersect(anchor_rect)
        try:
            self._validate_overlap_window(overlap, target_rect)
        except ValueError as exc:
            return None, None, None, trial_meta, str(exc)

        trial_meta["sampling_mode"] = "centered_working_canvas_feasible_pair_bucket"
        return clip, target_rect, anchor_rect, trial_meta, None

    def _crop(self, video: torch.Tensor, rect: WindowRect) -> torch.Tensor:
        return video[:, :, rect.top:rect.bottom, rect.left:rect.right].contiguous()

    def _build_from_rects(
        self,
        clip: torch.Tensor,
        target_rect: WindowRect,
        anchor_rect: WindowRect,
        clip_start: int,
        sample_seed: Optional[int],
        sample_index: Optional[int],
        original_size: Tuple[int, int],
        extra_meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        overlap = target_rect.intersect(anchor_rect)
        overlap = self._validate_overlap_window(overlap, target_rect)

        target_video_raw = self._crop(clip, target_rect)
        anchor_video_raw = self._crop(clip, anchor_rect)
        if target_video_raw.dtype == torch.uint8:
            target_video = _uint8_video_to_normalized_float(target_video_raw)
            anchor_video = _uint8_video_to_normalized_float(anchor_video_raw)
        else:
            target_video = target_video_raw.to(torch.float32)
            anchor_video = anchor_video_raw.to(torch.float32)

        # known=1, unknown=0 semantics를 target-local mask 위에 고정한다.
        condition_mask_frame = torch.zeros((1, self.target_height, self.target_width), dtype=torch.float32)
        local_top = overlap.top - target_rect.top
        local_left = overlap.left - target_rect.left
        condition_mask_frame[:, local_top: local_top + overlap.height, local_left: local_left + overlap.width] = 1.0
        condition_mask_video = condition_mask_frame.unsqueeze(1).expand(-1, clip.shape[1], -1, -1)
        condition_video = target_video * condition_mask_video
        loss_mask_video = 1.0 - condition_mask_video

        if self.relative_position_mode != RELATIVE_POSITION_MODE_ANCHOR_TOP_LEFT:
            raise ValueError(
                f"Unsupported relative_position_mode for production path: {self.relative_position_mode!r}"
            )

        relative_position = torch.tensor(
            [
                float(anchor_rect.top - target_rect.top),
                float(anchor_rect.left - target_rect.left),
                float(anchor_rect.height),
                float(anchor_rect.width),
                float(target_rect.height),
                float(target_rect.width),
            ],
            dtype=torch.float32,
        )

        sample_meta = {
            "clip_start": int(clip_start),
            "num_frames": int(clip.shape[1]),
            "sample_seed": None if sample_seed is None else int(sample_seed),
            "sample_index": None if sample_index is None else int(sample_index),
            "original_size_hw": [int(original_size[0]), int(original_size[1])],
            "source_size_before_working_pad_hw": [int(original_size[0]), int(original_size[1])],
            "final_working_size_hw": [int(clip.shape[-2]), int(clip.shape[-1])],
            "working_pad": {"top": 0, "bottom": 0, "left": 0, "right": 0},
            "working_pad_mode": "none",
            "working_transform": "identity_internal_canvas",
            "target_window_working": target_rect.to_dict(),
            "anchor_window_working": anchor_rect.to_dict(),
            "overlap_window_working": overlap.to_dict(),
            "alignment_note": "16px alignment applies to sampled target/anchor windows and overlap semantics.",
            "relative_position_mode": self.relative_position_mode,
            **self.geometry_contract_metadata(),
        }
        if extra_meta:
            sample_meta.update(extra_meta)

        return {
            "target_video": target_video.to(torch.float32),
            "anchor_video": anchor_video.to(torch.float32),
            "condition_video": condition_video.to(torch.float32),
            "condition_mask_video": condition_mask_video.to(torch.float32),
            "loss_mask_video": loss_mask_video.to(torch.float32),
            "relative_position": relative_position,
            "sample_meta": sample_meta,
        }

    def build(
        self,
        input_video: TensorLikeVideo,
        sample_seed: Optional[int] = None,
        sample_index: Optional[int] = None,
        explicit_target_rect: Optional[WindowRect] = None,
        explicit_anchor_rect: Optional[WindowRect] = None,
        original_size: Optional[Tuple[int, int]] = None,
        input_is_working_clip: bool = False,
        anchor_size_override: Optional[Tuple[int, int]] = None,
        timing_recorder: Optional[Callable[[str, float], None]] = None,
    ) -> Dict[str, Any]:
        _ = timing_recorder
        rng = random.Random(sample_seed)
        use_uint8_spatial_path = _is_image_sequence(input_video) or (
            isinstance(input_video, torch.Tensor) and input_video.dtype == torch.uint8
        )
        video = _normalize_video_uint8_tensor(input_video) if use_uint8_spatial_path else _normalize_video_tensor(input_video)
        clip, clip_start = self._sample_temporal_clip(video, rng)
        if input_is_working_clip:
            working_h, working_w = int(clip.shape[-2]), int(clip.shape[-1])
            preprocess_meta = {
                "final_working_size_hw": [working_h, working_w],
                "source_size_before_working_pad_hw": [working_h, working_w],
                "working_pad": {"top": 0, "bottom": 0, "left": 0, "right": 0},
                "working_pad_mode": "none",
                "working_transform": "explicit_working_clip",
                "sampling_mode": "explicit_working_clip",
            }
        else:
            prepared = self._prepare_working_clip(clip)
            clip = prepared["video"]
            preprocess_meta = dict(prepared)
            working_h, working_w = int(clip.shape[-2]), int(clip.shape[-1])

        if explicit_target_rect is not None or explicit_anchor_rect is not None:
            if explicit_target_rect is None or explicit_anchor_rect is None:
                raise ValueError("explicit_target_rect and explicit_anchor_rect must be provided together.")
            target_rect = explicit_target_rect
            anchor_rect = explicit_anchor_rect
            self._validate_rect(
                target_rect,
                working_h,
                working_w,
                expected_size=(self.target_height, self.target_width),
                name="target_window",
            )
            self._validate_rect(anchor_rect, working_h, working_w, name="anchor_window")
        else:
            clip, target_rect, anchor_rect, preprocess_meta = self._sample_centered_anchor_target_rects(
                clip,
                rng,
                anchor_size_override=anchor_size_override,
                preprocess_meta=preprocess_meta,
            )

        if not input_is_working_clip:
            final_h, final_w = int(clip.shape[-2]), int(clip.shape[-1])
            if final_h != self.working_height or final_w != self.working_width:
                raise AssertionError(
                    f"Training working clip drifted from fixed sample_size: got {final_h}x{final_w}, expected {self.working_height}x{self.working_width}."
                )

        preprocess_meta.setdefault("final_working_size_hw", [int(clip.shape[-2]), int(clip.shape[-1])])
        preprocess_meta.setdefault("source_size_before_working_pad_hw", [int(clip.shape[-2]), int(clip.shape[-1])])
        preprocess_meta.setdefault("working_pad", {"top": 0, "bottom": 0, "left": 0, "right": 0})
        preprocess_meta.setdefault("working_pad_mode", "none")
        preprocess_meta.setdefault("working_transform", "identity_internal_canvas")

        outputs = self._build_from_rects(
            clip=clip,
            target_rect=target_rect,
            anchor_rect=anchor_rect,
            clip_start=clip_start,
            sample_seed=sample_seed,
            sample_index=sample_index,
            original_size=original_size or tuple(preprocess_meta.get("original_size_hw", [working_h, working_w])),
            extra_meta=preprocess_meta,
        )
        return outputs


class ConditionLatentBuilder:
    """pixel-space condition -> Wan latent-space conditioning builder."""

    def __init__(
        self,
        vae: Any,
        device: Union[str, torch.device],
        torch_dtype: torch.dtype,
        latent_size: Tuple[int, int, int] = (21, 64, 64),
        token_patch_size: Tuple[int, int, int] = (1, 2, 2),
        tiled: bool = False,
        tile_size: Tuple[int, int] = (34, 34),
        tile_stride: Tuple[int, int] = (18, 16),
    ):
        self.vae = vae
        self.device = device
        self.torch_dtype = torch_dtype
        self.latent_size = latent_size
        self.token_patch_size = token_patch_size
        self.tiled = tiled
        self.tile_size = tile_size
        self.tile_stride = tile_stride

    def _encode_video(
        self,
        video: torch.Tensor,
        *,
        timing_recorder: Optional[Callable[[str, float], None]] = None,
        timing_section: Optional[str] = None,
    ) -> torch.Tensor:
        _ = (timing_recorder, timing_section)
        if self.vae is None:
            raise RuntimeError("ConditionLatentBuilder requires an attached Wan VAE.")
        # WanVideoVAE.encode()는 내부에서 sample별 single_encode 직전에 실제 device로 옮긴다.
        # 따라서 여기서 먼저 GPU/NPU로 전체 배치를 옮기면 host->device->host bounce만 늘어난다.
        batch_video = _ensure_batched_video(video).to(dtype=self.torch_dtype)
        with torch.no_grad():
            latents = self.vae.encode(
                _batch_videos_for_vae(batch_video),
                device=self.device,
                tiled=self.tiled,
                tile_size=self.tile_size,
                tile_stride=self.tile_stride,
            )
            latents = latents.to(dtype=self.torch_dtype, device=self.device)
        return latents.detach()

    def _downsample_mask_to_latents(self, condition_mask_video: torch.Tensor, latent_shape: Tuple[int, int, int]) -> torch.Tensor:
        mask = _ensure_batched_mask(condition_mask_video).to(dtype=torch.float32, device=self.device)
        mask = F.interpolate(mask, size=latent_shape, mode="nearest")
        _validate_known_unknown_semantics(mask, name="condition_mask_latents")
        return mask.to(dtype=self.torch_dtype, device=self.device)

    def latent_mask_to_token_mask(self, condition_mask_latents: torch.Tensor) -> torch.Tensor:
        pt, ph, pw = self.token_patch_size
        b, _, t, h, w = condition_mask_latents.shape
        if t % pt != 0 or h % ph != 0 or w % pw != 0:
            raise ValueError(
                f"Latent mask shape {(t, h, w)} is incompatible with token patch size {self.token_patch_size}."
            )
        token_mask = rearrange(
            condition_mask_latents,
            "b c (t pt) (h ph) (w pw) -> b (t h w) (c pt ph pw)",
            pt=pt,
            ph=ph,
            pw=pw,
        ).mean(dim=-1)
        rounded = token_mask.round()
        if not torch.allclose(token_mask, rounded, atol=1e-4):
            raise ValueError(
                "condition_mask_tokens contains partial tokens. This usually means window alignment or mask downsampling is wrong."
            )
        return rounded.to(dtype=self.torch_dtype, device=self.device)

    @staticmethod
    def build_token_timestep_map(condition_mask_tokens: torch.Tensor, timestep: Union[torch.Tensor, float, int]) -> torch.Tensor:
        if not isinstance(condition_mask_tokens, torch.Tensor):
            raise TypeError("condition_mask_tokens must be a torch.Tensor")
        batch_size = condition_mask_tokens.shape[0]
        if not isinstance(timestep, torch.Tensor):
            timestep = torch.tensor([float(timestep)], device=condition_mask_tokens.device, dtype=condition_mask_tokens.dtype)
        timestep = timestep.to(device=condition_mask_tokens.device, dtype=condition_mask_tokens.dtype)
        if timestep.ndim == 0:
            timestep = timestep.unsqueeze(0)
        if timestep.shape[0] == 1 and batch_size > 1:
            timestep = timestep.expand(batch_size)
        if timestep.shape[0] != batch_size:
            raise ValueError(f"timestep batch={timestep.shape[0]} does not match condition_mask_tokens batch={batch_size}.")

        unknown_mask_tokens = 1.0 - condition_mask_tokens
        # known token은 timestep 0, unknown token만 현재 timestep을 받도록 batch-aware map을 만든다.
        return unknown_mask_tokens * timestep.view(batch_size, 1)

    def build(
        self,
        target_video: torch.Tensor,
        condition_video: torch.Tensor,
        condition_mask_video: torch.Tensor,
        timestep: Optional[Union[torch.Tensor, float, int]] = None,
        timing_recorder: Optional[Callable[[str, float], None]] = None,
    ) -> Dict[str, torch.Tensor]:
        _ = timing_recorder
        target_latents = self._encode_video(
            target_video,
        )
        condition_latents_raw = self._encode_video(
            condition_video,
        )
        condition_mask_latents = self._downsample_mask_to_latents(condition_mask_video, target_latents.shape[2:])

        condition_latents = condition_latents_raw * condition_mask_latents
        unknown_mask_latents = 1.0 - condition_mask_latents
        condition_mask_tokens = self.latent_mask_to_token_mask(condition_mask_latents)

        outputs = {
            "input_latents": target_latents,
            "target_latents": target_latents,
            "condition_latents": condition_latents,
            "condition_latents_raw": condition_latents_raw,
            "condition_mask_latents": condition_mask_latents,
            "unknown_mask_latents": unknown_mask_latents,
            "condition_mask_tokens": condition_mask_tokens,
        }
        if timestep is not None:
            outputs["token_timestep_map"] = self.build_token_timestep_map(condition_mask_tokens, timestep)
        return outputs


def _compute_timestep_embeddings(
    dit: WanModel,
    latents: torch.Tensor,
    timestep: torch.Tensor,
    token_timestep_map: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """outpaint용 timestep embedding.

    - scalar timestep path: stock Wan과 동일한 `[B, dim]` -> `[B, 6, dim]`
    - token timestep path: `[B, N]` -> `[B, N, dim]` -> `[B, N, 6, dim]`
    """
    if token_timestep_map is not None:
        token_timestep_map = token_timestep_map.to(device=latents.device, dtype=latents.dtype)
        batch_size, num_tokens = token_timestep_map.shape
        flat_positions = token_timestep_map.reshape(-1)
        t = dit.time_embedding(sinusoidal_embedding_1d(dit.freq_dim, flat_positions).to(latents.dtype))
        t = t.reshape(batch_size, num_tokens, dit.dim)
        t_mod = dit.time_projection(t).unflatten(2, (6, dit.dim))
        return t, t_mod

    timestep = timestep.to(device=latents.device, dtype=latents.dtype)
    if timestep.ndim == 0:
        timestep = timestep.unsqueeze(0)
    t = dit.time_embedding(sinusoidal_embedding_1d(dit.freq_dim, timestep).to(latents.dtype))
    t_mod = dit.time_projection(t).unflatten(1, (6, dit.dim))
    return t, t_mod



def model_fn_wan_video_outpaint(
    dit: WanModel,
    motion_controller: Any = None,
    latents: torch.Tensor = None,
    timestep: torch.Tensor = None,
    context: torch.Tensor = None,
    clip_feature: Optional[torch.Tensor] = None,
    y: Optional[torch.Tensor] = None,
    layout_dit_input: Optional[TensorMapping] = None,
    condition_mask_tokens: Optional[torch.Tensor] = None,
    token_timestep_map: Optional[torch.Tensor] = None,
    use_gradient_checkpointing: bool = False,
    use_gradient_checkpointing_offload: bool = False,
    motion_bucket_id: Optional[torch.Tensor] = None,
    use_unified_sequence_parallel: bool = False,
    sliding_window_size: Optional[int] = None,
    sliding_window_stride: Optional[int] = None,
    **kwargs,
) -> torch.Tensor:
    """Wan outpaint 전용 custom model_fn.

    stock `model_fn_wan_video()`의 전체 기능을 복제하지 않고,
    outpaint v1에 필요한 single-path만 남긴 버전이다.

    지원하는 핵심 추가점
    ------------------
    - `layout_dit_input`
    - `condition_mask_tokens`
    - `token_timestep_map [B, N_tokens]`
    """
    if latents is None or timestep is None or context is None:
        raise ValueError("latents, timestep, context are required for model_fn_wan_video_outpaint().")
    if use_unified_sequence_parallel:
        raise NotImplementedError("v1 outpaint path intentionally excludes USP / sequence-parallel custom handling.")
    if sliding_window_size is not None or sliding_window_stride is not None:
        raise NotImplementedError("v1 outpaint path intentionally excludes temporal sliding-window tiling.")

    if token_timestep_map is None and condition_mask_tokens is not None:
        token_timestep_map = ConditionLatentBuilder.build_token_timestep_map(condition_mask_tokens, timestep)

    target_batch = int(context.shape[0])
    x = latents
    if x.shape[0] != target_batch:
        x = _repeat_batch_tensor(x, target_batch)
        if token_timestep_map is not None:
            token_timestep_map = _repeat_batch_tensor(token_timestep_map, target_batch)
        if condition_mask_tokens is not None:
            condition_mask_tokens = _repeat_batch_tensor(condition_mask_tokens, target_batch)
        layout_dit_input = _repeat_layout_batch(layout_dit_input, target_batch)
        y = _repeat_batch_tensor(y, target_batch) if y is not None else None
        clip_feature = _repeat_batch_tensor(clip_feature, target_batch) if clip_feature is not None else None

    t, t_mod = _compute_timestep_embeddings(dit, x, timestep, token_timestep_map)
    if motion_bucket_id is not None and motion_controller is not None:
        motion_mod = motion_controller(motion_bucket_id).unflatten(1, (6, dit.dim))
        if t_mod.ndim == 4:
            t_mod = t_mod + motion_mod.unsqueeze(1)
        else:
            t_mod = t_mod + motion_mod

    context = dit.text_embedding(context)

    # v1 outpaint baseline은 prompt-only T2V skeleton 위에 condition path만 얹는다.
    if y is not None and getattr(dit, "require_vae_embedding", False):
        x = torch.cat([x, y], dim=1)
    if clip_feature is not None and getattr(dit, "require_clip_embedding", False):
        clip_embedding = dit.img_emb(clip_feature)
        context = torch.cat([clip_embedding, context], dim=1)

    x = dit.patchify(x)
    f, h, w = x.shape[2:]
    x = rearrange(x, "b c f h w -> b (f h w) c").contiguous()

    freqs = torch.cat([
        dit.freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
        dit.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
        dit.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
    ], dim=-1).reshape(f * h * w, 1, -1).to(x.device)

    if token_timestep_map is not None and token_timestep_map.shape[1] != x.shape[1]:
        raise ValueError(
            f"token_timestep_map length={token_timestep_map.shape[1]} must match patchified token length={x.shape[1]}."
        )

    # layout_dit_input는 model_fn owner가 끝까지 운반해야 실제 DiTBlock seam에서 살아난다.
    for block in dit.blocks:
        x = gradient_checkpoint_forward(
            block,
            use_gradient_checkpointing,
            use_gradient_checkpointing_offload,
            x,
            context,
            t_mod,
            freqs,
            layout_dit_input,
        )

    x = dit.head(x, t)
    x = dit.unpatchify(x, (f, h, w))
    return x.to(dtype=latents.dtype)


class FlowMatchOutpaintLoss:
    """unknown-region masked FlowMatch loss wrapper."""

    def __call__(self, pipe: WanVideoOutpaintPipeline, **inputs) -> torch.Tensor:
        if pipe.dit is None:
            raise RuntimeError("pipe.dit is not attached.")
        if pipe.condition_builder is None:
            pipe._refresh_outpaint_modules()
        if pipe.condition_builder is None:
            raise RuntimeError("ConditionLatentBuilder is unavailable because VAE is not attached.")
        if not hasattr(pipe.scheduler, "timesteps") or not hasattr(pipe.scheduler, "linear_timesteps_weights"):
            # training loop가 별도로 set_timesteps(training=True)를 호출하지 않았더라도
            # loss helper 단독 사용 시 즉시 동작하도록 안전망을 둔다.
            pipe.scheduler.set_timesteps(
                num_inference_steps=pipe.scheduler.num_train_timesteps,
                training=True,
            )

        max_timestep_boundary = int(inputs.get("max_timestep_boundary", 1.0) * len(pipe.scheduler.timesteps))
        min_timestep_boundary = int(inputs.get("min_timestep_boundary", 0.0) * len(pipe.scheduler.timesteps))
        timestep_id = torch.randint(min_timestep_boundary, max_timestep_boundary, (1,))
        timestep = pipe.scheduler.timesteps[timestep_id].to(dtype=pipe.torch_dtype, device=pipe.device)

        input_latents = inputs["input_latents"].to(device=pipe.device, dtype=pipe.torch_dtype)
        condition_latents = inputs["condition_latents"].to(device=pipe.device, dtype=pipe.torch_dtype)
        condition_mask_latents = inputs["condition_mask_latents"].to(device=pipe.device, dtype=pipe.torch_dtype)
        unknown_mask_latents = inputs["unknown_mask_latents"].to(device=pipe.device, dtype=pipe.torch_dtype)
        condition_mask_tokens = inputs["condition_mask_tokens"].to(device=pipe.device, dtype=pipe.torch_dtype)
        context = inputs["context"].to(device=pipe.device, dtype=pipe.torch_dtype)

        layout_dit_input = inputs.get("layout_dit_input")
        if layout_dit_input is None and "anchor_video" in inputs and "relative_position" in inputs:
            layout_dit_input = pipe.build_layout_dit_input(
                anchor_video=inputs["anchor_video"],
                relative_position=inputs["relative_position"],
                condition_mask_tokens=condition_mask_tokens,
                sample_meta=inputs.get("sample_meta"),
            )

        noise = torch.randn_like(input_latents)
        noisy_target = pipe.scheduler.add_noise(input_latents, noise, timestep)

        # known region은 clean condition_latents, unknown region만 noisy target을 쓰는 것이 핵심 분기다.
        model_latents = condition_mask_latents * condition_latents + unknown_mask_latents * noisy_target
        token_timestep_map = inputs.get("token_timestep_map")
        if token_timestep_map is None:
            token_timestep_map = pipe.condition_builder.build_token_timestep_map(condition_mask_tokens, timestep)
        else:
            token_timestep_map = token_timestep_map.to(device=pipe.device, dtype=pipe.torch_dtype)

        models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
        noise_pred = pipe.model_fn(
            **models,
            latents=model_latents,
            timestep=timestep,
            context=context,
            layout_dit_input=layout_dit_input,
            condition_mask_tokens=condition_mask_tokens,
            token_timestep_map=token_timestep_map,
            use_gradient_checkpointing=inputs.get("use_gradient_checkpointing", False),
            use_gradient_checkpointing_offload=inputs.get("use_gradient_checkpointing_offload", False),
        )
        training_target = pipe.scheduler.training_target(input_latents, noise, timestep)

        # unknown_mask_latents는 channel=1 이므로 channel 차원으로 broadcast 하여 unknown-only MSE를 만든다.
        masked_sq_error = (noise_pred.float() - training_target.float()).pow(2) * unknown_mask_latents.float()
        denom = unknown_mask_latents.float().sum() * noise_pred.shape[1]
        denom = denom.clamp_min(1.0)
        loss = masked_sq_error.sum() / denom
        weight = pipe.scheduler.training_weight(timestep).to(device=pipe.device, dtype=loss.dtype)
        return loss * weight


class RoundTileInferenceHelper:
    """round/tile inference에서 공통으로 쓰는 geometry / merge helper 집합.

    이 클래스는 아직 full denoise loop 전체를 소유하지 않는다.
    대신 다음 단계에서 바로 재사용할 수 있는 building block을 제공한다.
    """

    def __init__(
        self,
        tile_height: int = DEFAULT_OUTPAINT_GEOMETRY.tile_size_hw[0],
        tile_width: int = DEFAULT_OUTPAINT_GEOMETRY.tile_size_hw[1],
        window_alignment: int = DEFAULT_OUTPAINT_GEOMETRY.window_alignment,
        latent_downsample: int = 8,
        default_overlap: int = DEFAULT_OUTPAINT_GEOMETRY.tile_overlap,
    ):
        self.tile_height = tile_height
        self.tile_width = tile_width
        self.window_alignment = window_alignment
        self.latent_downsample = latent_downsample
        self.default_overlap = default_overlap

    def fit_video_inside_canvas(
        self,
        source_video: torch.Tensor,
        canvas_height: int,
        canvas_width: int,
        pad_value: float = 0.0,
    ) -> Dict[str, Any]:
        video = _normalize_video_tensor(source_video)
        _, num_frames, src_h, src_w = video.shape
        # source는 먼저 stretch/fit 하지 않고,
        # 더 큰 outpaint canvas 중앙에 그대로 배치한다.
        if src_h > canvas_height or src_w > canvas_width:
            raise ValueError(
                f"Source clip {src_h}x{src_w} does not fit inside canvas {canvas_height}x{canvas_width}. "
                "Increase canvas size instead of implicitly resizing the known source region."
            )
        placed_h = int(src_h)
        placed_w = int(src_w)

        # full-canvas known mask도 이후 latent/token mask로 내려가므로,
        # placed window의 시작점은 16-grid에 맞춰 두어 partial token을 피한다.
        top = _round_down_to_multiple((canvas_height - placed_h) // 2, self.window_alignment)
        left = _round_down_to_multiple((canvas_width - placed_w) // 2, self.window_alignment)
        canvas = torch.full((video.shape[0], num_frames, canvas_height, canvas_width), pad_value, dtype=video.dtype)
        known_mask = torch.zeros((1, num_frames, canvas_height, canvas_width), dtype=torch.float32)
        canvas[:, :, top:top + placed_h, left:left + placed_w] = video
        known_mask[:, :, top:top + placed_h, left:left + placed_w] = 1.0

        return {
            "canvas_video": canvas,
            "known_mask_video": known_mask,
            "meta": {
                "source_size_hw": [int(src_h), int(src_w)],
                "canvas_size_hw": [int(canvas_height), int(canvas_width)],
                "resized_size_hw": [int(placed_h), int(placed_w)],
                "fit_scale": 1.0,
                "placed_window": WindowRect(top=top, left=left, height=placed_h, width=placed_w).to_dict(),
            },
        }

    def generate_tile_windows(
        self,
        canvas_height: int,
        canvas_width: int,
        overlap: Optional[int] = None,
    ) -> List[WindowRect]:
        overlap = self.default_overlap if overlap is None else int(overlap)
        stride_h = self.tile_height - overlap
        stride_w = self.tile_width - overlap
        if stride_h <= 0 or stride_w <= 0:
            raise ValueError("overlap must be smaller than tile size.")
        if stride_h % self.window_alignment != 0 or stride_w % self.window_alignment != 0:
            raise ValueError("tile stride must stay aligned to the configured grid.")

        def build_positions(length: int, tile: int, stride: int) -> List[int]:
            if length <= tile:
                return [0]
            positions = list(range(0, length - tile + 1, stride))
            last = length - tile
            if positions[-1] != last:
                positions.append(last)
            return positions

        tile_windows: List[WindowRect] = []
        for top in build_positions(canvas_height, self.tile_height, stride_h):
            for left in build_positions(canvas_width, self.tile_width, stride_w):
                tile_windows.append(WindowRect(top=top, left=left, height=self.tile_height, width=self.tile_width))
        return tile_windows

    def build_tile_condition(
        self,
        canvas_video: torch.Tensor,
        known_mask_video: torch.Tensor,
        target_rect: WindowRect,
        anchor_rect: WindowRect,
    ) -> Dict[str, Any]:
        builder = OutpaintSampleBuilder(
            target_height=self.tile_height,
            target_width=self.tile_width,
            num_frames=int(_normalize_video_tensor(canvas_video).shape[1]),
            window_alignment=self.window_alignment,
            relative_position_mode=RELATIVE_POSITION_MODE_ANCHOR_TOP_LEFT,
        )
        payload = builder.build(
            canvas_video,
            sample_seed=0,
            explicit_target_rect=target_rect,
            explicit_anchor_rect=anchor_rect,
            input_is_working_clip=True,
        )

        # inference에서는 geometry overlap뿐 아니라 현재 canvas의 known region도 함께 반영해야 한다.
        # 주의:
        # known_mask_video는 일반 RGB 비디오가 아니라 이미 0/1 semantics를 가진 mask다.
        # 따라서 `_normalize_video_tensor()`를 태우면 [0, 1] -> [-1, 1]로 바뀌어 잘못된 음수 mask가 생긴다.
        # 여기서는 mask 전용 경로로 batch/channel 형태만 맞추고 binary semantics는 그대로 유지한다.
        known_mask = _ensure_batched_mask(known_mask_video)[0].to(dtype=torch.float32)
        _validate_known_unknown_semantics(known_mask, name="known_mask_video")
        known_mask = known_mask[:, :, target_rect.top:target_rect.bottom, target_rect.left:target_rect.right]
        payload["condition_mask_video"] = payload["condition_mask_video"] * known_mask
        payload["condition_video"] = payload["target_video"] * payload["condition_mask_video"]
        payload["loss_mask_video"] = 1.0 - payload["condition_mask_video"]
        return payload

    def pixel_rect_to_latent_rect(self, rect: WindowRect) -> WindowRect:
        if rect.top % self.latent_downsample != 0 or rect.left % self.latent_downsample != 0:
            raise ValueError("pixel rect top/left must be divisible by latent_downsample.")
        if rect.height % self.latent_downsample != 0 or rect.width % self.latent_downsample != 0:
            raise ValueError("pixel rect size must be divisible by latent_downsample.")
        return WindowRect(
            top=rect.top // self.latent_downsample,
            left=rect.left // self.latent_downsample,
            height=rect.height // self.latent_downsample,
            width=rect.width // self.latent_downsample,
        )

    def _gaussian_weights_2d(
        self,
        tile_width: int,
        tile_height: int,
        nbatches: int,
        channels: int,
        t_length: int,
    ) -> torch.Tensor:
        """FYC-style normalized Gaussian tile contribution weights."""
        var = 0.01
        midpoint_x = (tile_width - 1) / 2
        midpoint_y = tile_height / 2
        x_probs = [
            math.exp(-((x - midpoint_x) * (x - midpoint_x)) / (tile_width * tile_width) / (2 * var))
            / math.sqrt(2 * math.pi * var)
            for x in range(tile_width)
        ]
        y_probs = [
            math.exp(-((y - midpoint_y) * (y - midpoint_y)) / (tile_height * tile_height) / (2 * var))
            / math.sqrt(2 * math.pi * var)
            for y in range(tile_height)
        ]
        weights = torch.tensor(y_probs, dtype=torch.float32).unsqueeze(1) * torch.tensor(x_probs, dtype=torch.float32).unsqueeze(0)
        return torch.tile(weights, (nbatches, channels, t_length, 1, 1))

    def merge_latent_tiles(
        self,
        tile_predictions: Sequence[torch.Tensor],
        tile_windows: Sequence[WindowRect],
        canvas_latent_shape: Tuple[int, int, int, int, int],
    ) -> torch.Tensor:
        if len(tile_predictions) != len(tile_windows):
            raise ValueError("tile_predictions and tile_windows must have the same length.")
        merged = torch.zeros(canvas_latent_shape, dtype=tile_predictions[0].dtype, device=tile_predictions[0].device)
        weight_sum = torch.zeros((canvas_latent_shape[0], 1, canvas_latent_shape[2], canvas_latent_shape[3], canvas_latent_shape[4]), dtype=torch.float32, device=tile_predictions[0].device)
        gaussian_weights_2d: Optional[torch.Tensor] = None

        for prediction, pixel_rect in zip(tile_predictions, tile_windows):
            latent_rect = self.pixel_rect_to_latent_rect(pixel_rect)
            _, _, _, tile_h, tile_w = prediction.shape
            if tile_h != latent_rect.height or tile_w != latent_rect.width:
                raise ValueError(
                    f"Tile latent shape {(tile_h, tile_w)} does not match rect-derived latent size {(latent_rect.height, latent_rect.width)}."
                )
            if gaussian_weights_2d is None:
                gaussian_weights_2d = self._gaussian_weights_2d(
                    tile_width=tile_w,
                    tile_height=tile_h,
                    nbatches=1,
                    channels=1,
                    t_length=prediction.shape[2],
                ).to(device=prediction.device, dtype=prediction.dtype)
            merged[:, :, :, latent_rect.top:latent_rect.bottom, latent_rect.left:latent_rect.right] += prediction * gaussian_weights_2d
            weight_sum[:, :, :, latent_rect.top:latent_rect.bottom, latent_rect.left:latent_rect.right] += gaussian_weights_2d.to(dtype=torch.float32)

        return merged / weight_sum.clamp_min(1e-6).to(dtype=merged.dtype)

    def reclamp_known_region(
        self,
        canvas_latents: torch.Tensor,
        known_latents: torch.Tensor,
        condition_mask_latents: torch.Tensor,
    ) -> torch.Tensor:
        return (1.0 - condition_mask_latents) * canvas_latents + condition_mask_latents * known_latents


__all__ = [
    "WanVideoOutpaintPipeline",
    "OutpaintSampleBuilder",
    "ConditionLatentBuilder",
    "model_fn_wan_video_outpaint",
    "FlowMatchOutpaintLoss",
    "RoundTileInferenceHelper",
    "WindowRect",
]
