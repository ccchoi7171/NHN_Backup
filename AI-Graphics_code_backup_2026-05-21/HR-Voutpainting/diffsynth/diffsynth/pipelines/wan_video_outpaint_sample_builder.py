from __future__ import annotations

import random
from typing import Any, Callable, Dict, Optional, Tuple

import torch

from .wan_video_outpaint_geometry import (
    DEFAULT_OUTPAINT_GEOMETRY,
    GEOMETRY_AUTHORITY_PATH,
    RELATIVE_POSITION_MODE_ANCHOR_TOP_LEFT,
)
from .wan_video_outpaint import (
    TensorLikeVideo,
    WindowRect,
    _aligned_max_origin,
    _direction_sign_from_centers,
    _is_image_sequence,
    _nearest_feasible_aligned_centered_origin,
    _normalize_video_tensor,
    _normalize_video_uint8_tensor,
    _replicate_pad_video_spatial,
    _round_down_to_multiple,
    _round_up_to_multiple,
    _uint8_video_to_normalized_float,
)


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
                f"Clip length {total_frames} is shorter than required num_frames={self.num_frames}. "
                "The outpaint sampler does not pad shorter clips."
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
            raise ValueError("target/anchor overlap is empty. The outpaint path requires at least one known overlap region.")
        if overlap.is_full_cover_of(target_rect):
            raise ValueError("target/anchor overlap is full coverage. The outpaint path requires a non-trivial unknown region.")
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
        buckets: Dict[str, list[WindowRect]] = {name: [] for name in bucket_names}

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


__all__ = ["OutpaintSampleBuilder", "WindowRect"]
