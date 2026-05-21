from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

THIS_FILE = Path(__file__).resolve()
DIFFSYNTH_ROOT = THIS_FILE.parents[3]
if str(DIFFSYNTH_ROOT) not in sys.path:
    sys.path.insert(0, str(DIFFSYNTH_ROOT))

import torch
import torch.distributed as dist

from diffsynth.pipelines.wan_video_outpaint_geometry import DEFAULT_OUTPAINT_GEOMETRY, derive_internal_canvas_size_hw

ModelConfig = None
ConditionLatentBuilder = None
RoundTileInferenceHelper = None
WanVideoOutpaintPipeline = None
WindowRect = None


def lazy_import_diffsynth() -> tuple[Any, Any, Any, Any, Any]:
    global ModelConfig, ConditionLatentBuilder, RoundTileInferenceHelper, WanVideoOutpaintPipeline, WindowRect
    if any(symbol is None for symbol in (ModelConfig, ConditionLatentBuilder, RoundTileInferenceHelper, WanVideoOutpaintPipeline, WindowRect)):
        from diffsynth.core.loader.config import ModelConfig as _ModelConfig
        from diffsynth.pipelines.wan_video_outpaint import (
            ConditionLatentBuilder as _ConditionLatentBuilder,
            RoundTileInferenceHelper as _RoundTileInferenceHelper,
            WanVideoOutpaintPipeline as _WanVideoOutpaintPipeline,
            WindowRect as _WindowRect,
        )
        ModelConfig = _ModelConfig
        ConditionLatentBuilder = _ConditionLatentBuilder
        RoundTileInferenceHelper = _RoundTileInferenceHelper
        WanVideoOutpaintPipeline = _WanVideoOutpaintPipeline
        WindowRect = _WindowRect
    return ModelConfig, ConditionLatentBuilder, RoundTileInferenceHelper, WanVideoOutpaintPipeline, WindowRect


def _lazy_import_diffsynth() -> None:
    lazy_import_diffsynth()


def parse_hw(value: str) -> Tuple[int, int]:
    for sep in ("x", "X", ","):
        if sep in value:
            h, w = value.split(sep, 1)
            return int(h), int(w)
    raise ValueError(f"Expected HxW format, got: {value}")


def _align_up(value: int, divisor: int = 16) -> int:
    return int(math.ceil(value / divisor) * divisor)


def compute_round_canvas_sizes(
    input_size: Tuple[int, int],
    target_size: Tuple[int, int],
    *,
    min_overlap: Tuple[int, int],
    window_size: Tuple[int, int],
) -> List[Tuple[int, int]]:
    """Centered source placement를 유지하면서 target canvas까지 확장하는 round schedule."""
    input_h, input_w = int(input_size[0]), int(input_size[1])
    target_h, target_w = int(target_size[0]), int(target_size[1])
    window_h, window_w = int(window_size[0]), int(window_size[1])
    min_overlap_h, min_overlap_w = int(min_overlap[0]), int(min_overlap[1])

    if target_h < input_h or target_w < input_w:
        raise ValueError(f"Final canvas {target_h}x{target_w} must be >= source size {input_h}x{input_w}.")
    if target_h <= window_h and target_w <= window_w:
        return [(_align_up(target_h), _align_up(target_w))]
    if target_h < input_h + window_h - min_overlap_h and target_w < input_w + window_w - min_overlap_w:
        return [(_align_up(target_h), _align_up(target_w))]

    num_round_h = int(math.ceil(((target_h - input_h) / 2.0) / max(1, (window_h - min_overlap_h))))
    num_round_w = int(math.ceil(((target_w - input_w) / 2.0) / max(1, (window_w - min_overlap_w))))
    num_round = max(1, num_round_h, num_round_w)

    canvas_sizes: List[Tuple[int, int]] = []
    for round_id in range(max(0, num_round - 1)):
        interp_h = input_h + (round_id + 1) * int((target_h - input_h) / num_round)
        interp_w = input_w + (round_id + 1) * int((target_w - input_w) / num_round)
        canvas_sizes.append((_align_up(interp_h), _align_up(interp_w)))
    canvas_sizes.append((_align_up(target_h), _align_up(target_w)))
    return canvas_sizes


def compute_round_canvas_sizes_for_export_target(
    input_size: Tuple[int, int],
    export_target_size: Tuple[int, int],
    *,
    geometry=DEFAULT_OUTPAINT_GEOMETRY,
    min_overlap: Optional[Tuple[int, int]] = None,
    window_size: Optional[Tuple[int, int]] = None,
) -> List[Tuple[int, int]]:
    internal_target = derive_internal_canvas_size_hw(
        export_target_size,
        crop_rule=geometry.export_crop,
        alignment=geometry.window_alignment,
    )
    resolved_window = tuple(int(value) for value in (window_size or geometry.tile_size_hw))
    resolved_overlap = tuple(int(value) for value in (min_overlap or (geometry.tile_overlap, geometry.tile_overlap)))
    return compute_round_canvas_sizes(
        input_size,
        internal_target,
        min_overlap=resolved_overlap,
        window_size=resolved_window,
    )


@dataclass
class TileStaticState:
    window: WindowRect
    condition_latents: torch.Tensor
    condition_mask_latents: torch.Tensor
    unknown_mask_latents: torch.Tensor
    condition_mask_tokens: torch.Tensor
    condition_token_roles: torch.Tensor
    relative_position: torch.Tensor
    relative_position_emb: torch.Tensor
    sample_meta: Dict[str, Any]


@dataclass
class DistributedState:
    rank: int
    local_rank: int
    world_size: int
    device: str
    is_main_process: bool


def init_distributed(device: str, *, backend: str, timeout_minutes: int) -> DistributedState:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if not str(device).startswith("cuda") and backend == "nccl":
        backend = "gloo"
    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group(
            backend=backend,
            init_method="env://",
            timeout=timedelta(minutes=int(timeout_minutes)),
        )
    if world_size > 1 and str(device).startswith("cuda"):
        torch.cuda.set_device(local_rank)
        device = f"cuda:{local_rank}"
    return DistributedState(
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        device=device,
        is_main_process=(rank == 0),
    )


def cleanup_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def gather_ordered_tile_latents(
    local_latents: torch.Tensor,
    local_indices: torch.Tensor,
    *,
    total_tiles: int,
) -> List[torch.Tensor]:
    if not dist.is_available() or not dist.is_initialized():
        ordered: List[Optional[torch.Tensor]] = [None] * total_tiles
        for local_id, global_index in enumerate(local_indices.tolist()):
            ordered[int(global_index)] = local_latents[local_id:local_id + 1]
        if any(item is None for item in ordered):
            raise RuntimeError("Single-process gather could not rebuild a full tile latent list.")
        return [item for item in ordered if item is not None]

    world_size = dist.get_world_size()
    device = local_latents.device
    local_count = torch.tensor([local_latents.shape[0]], device=device, dtype=torch.long)
    gathered_counts = [torch.zeros_like(local_count) for _ in range(world_size)]
    dist.all_gather(gathered_counts, local_count)
    max_count = max(int(count.item()) for count in gathered_counts)
    padded_latents = torch.zeros((max_count, *local_latents.shape[1:]), device=device, dtype=local_latents.dtype)
    if local_latents.shape[0] > 0:
        padded_latents[: local_latents.shape[0]] = local_latents
    padded_indices = torch.full((max_count,), -1, device=device, dtype=torch.long)
    if local_indices.numel() > 0:
        padded_indices[: local_indices.numel()] = local_indices

    gathered_latents = [torch.zeros_like(padded_latents) for _ in range(world_size)]
    gathered_indices = [torch.zeros_like(padded_indices) for _ in range(world_size)]
    dist.all_gather(gathered_latents, padded_latents)
    dist.all_gather(gathered_indices, padded_indices)

    ordered: List[Optional[torch.Tensor]] = [None] * total_tiles
    for rank_id, count in enumerate(gathered_counts):
        limit = int(count.item())
        for local_id in range(limit):
            global_index = int(gathered_indices[rank_id][local_id].item())
            if global_index < 0:
                continue
            ordered[global_index] = gathered_latents[rank_id][local_id:local_id + 1]
    if any(item is None for item in ordered):
        missing = [index for index, item in enumerate(ordered) if item is None]
        raise RuntimeError(f"Distributed gather missed tile latents for indices: {missing[:8]}")
    return [item for item in ordered if item is not None]


def build_full_canvas_condition_builder(
    pipe: WanVideoOutpaintPipeline,
    canvas_height: int,
    canvas_width: int,
    *,
    tiled: bool,
    tile_size: Tuple[int, int],
    tile_stride: Tuple[int, int],
) -> ConditionLatentBuilder:
    _lazy_import_diffsynth()
    latent_t = int((pipe.num_frames - 1) // 4 + 1)
    latent_h = int(canvas_height // pipe.vae.upsampling_factor)
    latent_w = int(canvas_width // pipe.vae.upsampling_factor)
    return ConditionLatentBuilder(
        vae=pipe.vae,
        device=pipe.device,
        torch_dtype=pipe.torch_dtype,
        latent_size=(latent_t, latent_h, latent_w),
        token_patch_size=(1, 2, 2),
        tiled=tiled,
        tile_size=tile_size,
        tile_stride=tile_stride,
    )


def window_from_dict(payload: Dict[str, Any]) -> WindowRect:
    _lazy_import_diffsynth()
    return WindowRect(top=int(payload["top"]), left=int(payload["left"]), height=int(payload["height"]), width=int(payload["width"]))
