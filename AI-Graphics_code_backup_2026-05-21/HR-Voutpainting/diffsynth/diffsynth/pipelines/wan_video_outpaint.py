"""Wan 비디오 outpainting 파이프라인 확장을 위한 작업 특화 모듈.

이 파일은 Wan 비디오 outpainting에 필요한 helper와 layout-conditioning transport를
한 곳에 모아 둔다.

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
- 이 구현은 MainPLAN이 강조한 **single-path correctness** 를 따른다.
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
from ..models.wan_video_outpaint_layout import (
    LAYOUT_CONTRACT_VERSION,
    LAYOUT_ENCODER_ARCHITECTURE,
    LayoutConditioningPayload,
    RREEncoder,
    RREFusion,
    SAMLayoutEncoder,
    WanOutpaintLayoutAttention,
)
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


def _repeat_layout_batch(
    layout_dit_input: Optional[Union[TensorMapping, LayoutConditioningPayload]],
    target_batch: int,
) -> Optional[Union[Dict[str, Any], LayoutConditioningPayload]]:
    if layout_dit_input is None:
        return None

    payload_type = LayoutConditioningPayload if isinstance(layout_dit_input, LayoutConditioningPayload) else None
    payload_dict = layout_dit_input.to_dict() if payload_type is not None else dict(layout_dit_input)

    repeated: Dict[str, Any] = {}
    for key, value in payload_dict.items():
        if isinstance(value, torch.Tensor) and value.ndim > 0:
            repeated[key] = _repeat_batch_tensor(value, target_batch)
        elif isinstance(value, list) and len(value) > 0 and len(value) != target_batch:
            if target_batch % len(value) != 0:
                raise ValueError(f"Cannot repeat layout meta list length {len(value)} -> {target_batch}.")
            repeated[key] = value * (target_batch // len(value))
        else:
            repeated[key] = value

    if payload_type is not None:
        return LayoutConditioningPayload(**repeated)
    return repeated


def _prepare_optional_layout_tokens(
    *,
    name: str,
    tokens: Optional[torch.Tensor],
    batch_size: int,
    hidden_dim: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Optional[torch.Tensor]:
    if tokens is None:
        return None
    tokens = tokens.to(device=device, dtype=dtype)
    if tokens.ndim != 3:
        raise ValueError(f"{name} must be [B,N,C], got {tuple(tokens.shape)}.")
    if tokens.shape[0] != batch_size:
        raise ValueError(
            f"{name} batch must match relative_position batch. "
            f"Got {tokens.shape[0]} vs {batch_size}."
        )
    if tokens.shape[-1] != hidden_dim:
        raise ValueError(
            f"{name} hidden dim must match layout token dim. "
            f"Got {tokens.shape[-1]} vs {hidden_dim}."
        )
    return tokens


def _validate_spatial_layout_grid_contract(
    *,
    layout_spatial_fine_tokens: Optional[torch.Tensor],
    layout_spatial_coarse_tokens: Optional[torch.Tensor],
    layout_spatial_grid_hw: Optional[Tuple[int, int]],
) -> Optional[Tuple[int, int]]:
    if layout_spatial_grid_hw is None:
        return None
    if len(layout_spatial_grid_hw) != 2:
        raise ValueError(f"layout_spatial_grid_hw must contain (H, W), got {layout_spatial_grid_hw}.")
    grid_h, grid_w = (int(layout_spatial_grid_hw[0]), int(layout_spatial_grid_hw[1]))
    if grid_h <= 0 or grid_w <= 0:
        raise ValueError(f"layout_spatial_grid_hw must be positive, got {(grid_h, grid_w)}.")
    if layout_spatial_fine_tokens is None:
        return (grid_h, grid_w)

    tokens_per_frame = grid_h * grid_w
    if layout_spatial_fine_tokens.shape[1] % tokens_per_frame != 0:
        raise ValueError(
            "layout_spatial_fine_tokens must preserve frame-local grid ordering. "
            f"Got tokens={layout_spatial_fine_tokens.shape[1]}, grid_hw={(grid_h, grid_w)}."
        )
    if layout_spatial_coarse_tokens is None:
        return (grid_h, grid_w)

    num_frames = layout_spatial_fine_tokens.shape[1] // tokens_per_frame
    coarse_tokens_per_frame = ((grid_h + 1) // 2) * ((grid_w + 1) // 2)
    expected_coarse_tokens = num_frames * coarse_tokens_per_frame
    if layout_spatial_coarse_tokens.shape[1] != expected_coarse_tokens:
        raise ValueError(
            "layout_spatial_coarse_tokens must match frame-local 2x2 pooled grid size. "
            f"Expected {expected_coarse_tokens}, got {layout_spatial_coarse_tokens.shape[1]}."
        )
    return (grid_h, grid_w)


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


from .wan_video_outpaint_condition_builder import ConditionLatentBuilder
from .wan_video_outpaint_sample_builder import OutpaintSampleBuilder, WindowRect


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
        seam_sync_strength: float = 0.0,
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
        # outpaint wrapper는 기본 training 스케줄을 즉시 준비해 둔다.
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
        # 현재 outpaint path에서 사용하지 않는 다른 고급 분기는 일부러 제외한다.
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
        self.layout_encoder: Optional[SAMLayoutEncoder] = None
        self.rre_encoder: Optional[RREEncoder] = None
        self.rre_fusion: Optional[RREFusion] = None
        self.layout_contract_version = int(LAYOUT_CONTRACT_VERSION)
        self.layout_encoder_architecture = str(LAYOUT_ENCODER_ARCHITECTURE)
        self.seam_sync_strength = float(seam_sync_strength)
        self.sam_model_type = "vit_b"
        self.sam_checkpoint_path: Optional[str] = None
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
        self.configure_layout_attention_runtime(seam_sync_strength=self.seam_sync_strength)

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
    def from_pretrained(
        cls,
        *args,
        enable_layout_attn: bool = True,
        seam_sync_strength: float = 0.0,
        **kwargs,
    ) -> "WanVideoOutpaintPipeline":
        """stock Wan loader를 재사용한 뒤 outpaint helper를 덧붙인다.

        `model_configs.py` 가 아직 outpaint variant를 직접 만들지 않았더라도,
        `enable_layout_attn=True` 이면 런타임에서 block마다 layout branch를 붙일 수 있게 한다.
        """
        from .wan_video import WanVideoPipeline  # lazy import: stock loader는 실제 필요 시에만 불러온다.

        stock_pipe = WanVideoPipeline.from_pretrained(*args, **kwargs)
        pipe = cls(
            device=stock_pipe.device,
            torch_dtype=stock_pipe.torch_dtype,
            seam_sync_strength=seam_sync_strength,
        )
        pipe.attach_stock_components(
            stock_pipe,
            enable_layout_attn=enable_layout_attn,
        )
        return pipe

    def attach_stock_components(
        self,
        stock_pipe: Any,
        enable_layout_attn: bool = True,
    ) -> None:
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
        self.configure_layout_attention_runtime()

    def configure_layout_attention_runtime(
        self,
        *,
        seam_sync_strength: Optional[float] = None,
    ) -> None:
        if seam_sync_strength is not None:
            self.seam_sync_strength = float(max(0.0, min(1.0, seam_sync_strength)))

    def _refresh_outpaint_modules(self) -> None:
        dim = int(getattr(self.dit, "dim", 1536))
        if (
            self.layout_encoder is None
            or getattr(self.layout_encoder, "dim", dim) != dim
            or getattr(self.layout_encoder, "layout_encoder_architecture", None) != self.layout_encoder_architecture
        ):
            self.layout_encoder = SAMLayoutEncoder(dim=dim).to(device=self.device, dtype=self.torch_dtype)
            if self.sam_checkpoint_path is not None:
                self.layout_encoder.configure_sam(
                    checkpoint_path=self.sam_checkpoint_path,
                    model_type=self.sam_model_type,
                    device=self.device,
                )
        if self.rre_encoder is None or getattr(self.rre_encoder, "dim", dim) != dim:
            self.rre_encoder = RREEncoder(dim=dim).to(device=self.device, dtype=self.torch_dtype)
        if self.rre_fusion is None or getattr(self.rre_fusion, "dim", dim) != dim:
            self.rre_fusion = RREFusion(dim=dim).to(device=self.device, dtype=self.torch_dtype)
        if self.vae is not None:
            self.condition_builder = ConditionLatentBuilder(
                vae=self.vae,
                device=self.device,
                torch_dtype=self.torch_dtype,
            )

    def configure_layout_backbone(
        self,
        *,
        sam_checkpoint_path: Optional[str],
        sam_model_type: str = "vit_b",
    ) -> None:
        self.sam_checkpoint_path = None if sam_checkpoint_path is None else str(sam_checkpoint_path)
        self.sam_model_type = str(sam_model_type)
        self._refresh_outpaint_modules()
        if self.layout_encoder is None:
            raise RuntimeError("layout_encoder is unavailable after refresh.")
        self.layout_encoder.configure_sam(
            checkpoint_path=self.sam_checkpoint_path,
            model_type=self.sam_model_type,
            device=self.device,
        )

    def _enable_layout_branch_on_dit(self, dit: WanModel) -> None:
        """stock loader가 layout branch=False 로 만든 DiT에도 런타임에서 branch를 붙인다."""
        for block in dit.blocks:
            block.enable_layout_attn = True
            if getattr(block, "layout_attn", None) is None:
                ref_param = block.modulation
                block.layout_attn = WanOutpaintLayoutAttention(
                    dim=block.dim,
                    num_heads=block.num_heads,
                    eps=1e-6,
                ).to(device=ref_param.device, dtype=ref_param.dtype)
                block.layout_alpha = nn.Parameter(torch.zeros(1, device=ref_param.device, dtype=ref_param.dtype))

    def is_layout_branch_enabled(self) -> bool:
        if self.dit is None:
            return False
        blocks = getattr(self.dit, "blocks", None)
        if blocks is None:
            return False
        return any(getattr(block, "layout_attn", None) is not None for block in blocks)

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
        anchor_features: Optional[torch.Tensor] = None,
        anchor_latents: Optional[torch.Tensor] = None,
        relative_position: Optional[torch.Tensor] = None,
        condition_mask_tokens: Optional[torch.Tensor] = None,
        condition_token_roles: Optional[torch.Tensor] = None,
        sample_meta: Optional[Any] = None,
    ) -> LayoutConditioningPayload:
        if self.layout_encoder is None or self.rre_encoder is None or self.rre_fusion is None:
            self._refresh_outpaint_modules()
        if self.layout_encoder is None or self.rre_encoder is None or self.rre_fusion is None:
            raise RuntimeError("layout modules are not initialized.")
        if relative_position is None:
            raise ValueError("relative_position is required to build layout_dit_input.")

        layout_out = self.layout_encoder(
            anchor_video=anchor_video,
            anchor_features=anchor_features,
            anchor_latents=anchor_latents,
            return_dict=True,
        )
        return self.build_layout_conditioning_payload(
            layout_tokens_pre_rre=layout_out["layout_tokens_pre_rre"],
            relative_position=relative_position,
            layout_spatial_fine_tokens=layout_out.get("layout_spatial_fine_tokens"),
            layout_spatial_coarse_tokens=layout_out.get("layout_spatial_coarse_tokens"),
            layout_spatial_grid_hw=layout_out.get("layout_spatial_grid_hw"),
            condition_mask_tokens=condition_mask_tokens,
            condition_token_roles=condition_token_roles,
            sample_meta=sample_meta,
        )

    def build_layout_conditioning_payload(
        self,
        *,
        layout_tokens_pre_rre: torch.Tensor,
        relative_position: torch.Tensor,
        relative_position_emb: Optional[torch.Tensor] = None,
        layout_spatial_fine_tokens: Optional[torch.Tensor] = None,
        layout_spatial_coarse_tokens: Optional[torch.Tensor] = None,
        layout_spatial_grid_hw: Optional[Tuple[int, int]] = None,
        condition_mask_tokens: Optional[torch.Tensor] = None,
        condition_token_roles: Optional[torch.Tensor] = None,
        sample_meta: Optional[Any] = None,
    ) -> LayoutConditioningPayload:
        if self.rre_encoder is None or self.rre_fusion is None:
            self._refresh_outpaint_modules()
        if self.rre_encoder is None or self.rre_fusion is None:
            raise RuntimeError("RRE modules are not initialized.")

        if isinstance(sample_meta, dict):
            meta = [sample_meta]
        else:
            meta = sample_meta
        if relative_position.ndim == 1:
            relative_position = relative_position.unsqueeze(0)
        relative_position = relative_position.to(device=self.device, dtype=self.torch_dtype)
        if relative_position_emb is None:
            relative_position_emb = self.rre_encoder(relative_position)
        else:
            relative_position_emb = relative_position_emb.to(device=self.device, dtype=self.torch_dtype)

        layout_tokens_pre_rre = layout_tokens_pre_rre.to(device=self.device, dtype=self.torch_dtype)
        hidden_dim = layout_tokens_pre_rre.shape[-1]
        layout_spatial_fine_tokens = _prepare_optional_layout_tokens(
            name="layout_spatial_fine_tokens",
            tokens=layout_spatial_fine_tokens,
            batch_size=relative_position.shape[0],
            hidden_dim=hidden_dim,
            device=self.device,
            dtype=self.torch_dtype,
        )
        layout_spatial_coarse_tokens = _prepare_optional_layout_tokens(
            name="layout_spatial_coarse_tokens",
            tokens=layout_spatial_coarse_tokens,
            batch_size=relative_position.shape[0],
            hidden_dim=hidden_dim,
            device=self.device,
            dtype=self.torch_dtype,
        )
        layout_spatial_grid_hw = _validate_spatial_layout_grid_contract(
            layout_spatial_fine_tokens=layout_spatial_fine_tokens,
            layout_spatial_coarse_tokens=layout_spatial_coarse_tokens,
            layout_spatial_grid_hw=layout_spatial_grid_hw,
        )
        if condition_mask_tokens is not None:
            condition_mask_tokens = condition_mask_tokens.to(device=self.device, dtype=self.torch_dtype)
        if condition_token_roles is not None:
            condition_token_roles = condition_token_roles.to(device=self.device, dtype=self.torch_dtype)
        if layout_tokens_pre_rre.shape[0] != relative_position.shape[0]:
            raise ValueError(
                "layout_tokens_pre_rre batch must match relative_position batch. "
                f"Got {layout_tokens_pre_rre.shape[0]} vs {relative_position.shape[0]}."
            )
        layout_memory_tokens = self.rre_fusion(layout_tokens_pre_rre, relative_position_emb)
        return LayoutConditioningPayload(
            layout_tokens_pre_rre=layout_tokens_pre_rre,
            relative_position=relative_position,
            relative_position_emb=relative_position_emb,
            layout_memory_tokens=layout_memory_tokens,
            layout_spatial_fine_tokens=layout_spatial_fine_tokens,
            layout_spatial_coarse_tokens=layout_spatial_coarse_tokens,
            layout_spatial_grid_hw=layout_spatial_grid_hw,
            condition_mask_tokens=condition_mask_tokens,
            condition_token_roles=condition_token_roles,
            meta=meta,
            layout_contract_version=self.layout_contract_version,
        )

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
        layout_dit_input = None
        if self.is_layout_branch_enabled():
            layout_dit_input = self.build_layout_dit_input(
                anchor_video=batched_sample["anchor_video"],
                relative_position=batched_sample["relative_position"],
                condition_mask_tokens=latent_outputs["condition_mask_tokens"],
                condition_token_roles=latent_outputs.get("condition_token_roles"),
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
    outpaint에 필요한 single-path만 남긴 버전이다.

    지원하는 핵심 추가점
    ------------------
    - `layout_dit_input`
    - `condition_mask_tokens`
    - `token_timestep_map [B, N_tokens]`
    """
    if latents is None or timestep is None or context is None:
        raise ValueError("latents, timestep, context are required for model_fn_wan_video_outpaint().")
    if use_unified_sequence_parallel:
        raise NotImplementedError("Outpaint path intentionally excludes USP / sequence-parallel custom handling.")
    if sliding_window_size is not None or sliding_window_stride is not None:
        raise NotImplementedError("Outpaint path intentionally excludes temporal sliding-window tiling.")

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

    # 현재 outpaint path는 prompt-only T2V skeleton 위에 condition path만 얹는다.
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
        condition_token_roles = inputs.get("condition_token_roles")
        if condition_token_roles is not None:
            condition_token_roles = condition_token_roles.to(device=pipe.device, dtype=pipe.torch_dtype)
        context = inputs["context"].to(device=pipe.device, dtype=pipe.torch_dtype)

        layout_dit_input = inputs.get("layout_dit_input")
        if (
            layout_dit_input is None
            and pipe.is_layout_branch_enabled()
            and "anchor_video" in inputs
            and "relative_position" in inputs
        ):
            layout_dit_input = pipe.build_layout_dit_input(
                anchor_video=inputs["anchor_video"],
                relative_position=inputs["relative_position"],
                condition_mask_tokens=condition_mask_tokens,
                condition_token_roles=condition_token_roles,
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

    def synchronize_overlap_latents(
        self,
        tile_predictions: Sequence[torch.Tensor],
        tile_windows: Sequence[WindowRect],
        *,
        canvas_latent_shape: Tuple[int, int, int, int, int],
        unknown_mask_latents: Optional[Sequence[torch.Tensor]] = None,
        seam_sync_strength: float = 0.0,
    ) -> List[torch.Tensor]:
        if len(tile_predictions) != len(tile_windows):
            raise ValueError("tile_predictions and tile_windows must have the same length.")
        if unknown_mask_latents is not None and len(unknown_mask_latents) != len(tile_predictions):
            raise ValueError("unknown_mask_latents must match tile_predictions length when provided.")
        if seam_sync_strength <= 0.0 or len(tile_predictions) <= 1:
            return [prediction.clone() for prediction in tile_predictions]

        device = tile_predictions[0].device
        dtype = tile_predictions[0].dtype
        consensus = torch.zeros(canvas_latent_shape, dtype=dtype, device=device)
        weight_sum = torch.zeros(
            (canvas_latent_shape[0], 1, canvas_latent_shape[2], canvas_latent_shape[3], canvas_latent_shape[4]),
            dtype=torch.float32,
            device=device,
        )
        coverage = torch.zeros_like(weight_sum)
        gaussian_cache: Dict[Tuple[int, int, int], torch.Tensor] = {}

        for prediction, pixel_rect in zip(tile_predictions, tile_windows):
            latent_rect = self.pixel_rect_to_latent_rect(pixel_rect)
            _, _, t_length, tile_h, tile_w = prediction.shape
            cache_key = (tile_h, tile_w, t_length)
            gaussian_weights = gaussian_cache.get(cache_key)
            if gaussian_weights is None:
                gaussian_weights = self._gaussian_weights_2d(
                    tile_width=tile_w,
                    tile_height=tile_h,
                    nbatches=1,
                    channels=1,
                    t_length=t_length,
                ).to(device=device, dtype=dtype)
                gaussian_cache[cache_key] = gaussian_weights

            consensus[:, :, :, latent_rect.top:latent_rect.bottom, latent_rect.left:latent_rect.right] += prediction * gaussian_weights
            weight_sum[:, :, :, latent_rect.top:latent_rect.bottom, latent_rect.left:latent_rect.right] += gaussian_weights.to(dtype=torch.float32)
            coverage[:, :, :, latent_rect.top:latent_rect.bottom, latent_rect.left:latent_rect.right] += 1.0

        consensus = consensus / weight_sum.clamp_min(1e-6).to(dtype=dtype)
        synced_predictions: List[torch.Tensor] = []
        for tile_index, (prediction, pixel_rect) in enumerate(zip(tile_predictions, tile_windows)):
            latent_rect = self.pixel_rect_to_latent_rect(pixel_rect)
            overlap_mask = coverage[:, :, :, latent_rect.top:latent_rect.bottom, latent_rect.left:latent_rect.right] > 1.0
            if unknown_mask_latents is not None:
                overlap_mask = overlap_mask & (unknown_mask_latents[tile_index].to(device=device, dtype=torch.float32) > 0.5)
            if not overlap_mask.any():
                synced_predictions.append(prediction.clone())
                continue
            consensus_crop = consensus[:, :, :, latent_rect.top:latent_rect.bottom, latent_rect.left:latent_rect.right]
            blend_mask = overlap_mask.to(dtype=dtype)
            synced = prediction * (1.0 - blend_mask * seam_sync_strength) + consensus_crop * (blend_mask * seam_sync_strength)
            synced_predictions.append(synced)
        return synced_predictions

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
