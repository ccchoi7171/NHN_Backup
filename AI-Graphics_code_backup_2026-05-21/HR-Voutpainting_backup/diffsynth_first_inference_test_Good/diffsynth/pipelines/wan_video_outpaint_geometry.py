from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Sequence, Tuple


GEOMETRY_AUTHORITY_PATH = "diffsynth.pipelines.wan_video_outpaint_geometry"
RELATIVE_POSITION_MODE_ANCHOR_TOP_LEFT = "anchor_top_left_minus_target_top_left"
ANCHOR_POLICY_CENTERED_DYNAMIC_SOURCE_WINDOW = "centered_dynamic_source_window"


def _pair_to_int_tuple(value: Sequence[int], *, name: str) -> Tuple[int, int]:
    if len(value) != 2:
        raise ValueError(f"{name} must have length 2, got {value!r}.")
    return int(value[0]), int(value[1])


def _quad_to_int_tuple(value: Sequence[int], *, name: str) -> Tuple[int, int, int, int]:
    if len(value) != 4:
        raise ValueError(f"{name} must have length 4, got {value!r}.")
    return int(value[0]), int(value[1]), int(value[2]), int(value[3])


@dataclass(frozen=True)
class ExportCropRule:
    top: int = 4
    bottom: int = 4
    left: int = 0
    right: int = 0

    def to_dict(self) -> Dict[str, int]:
        return {
            "top": int(self.top),
            "bottom": int(self.bottom),
            "left": int(self.left),
            "right": int(self.right),
        }

    @property
    def total_vertical(self) -> int:
        return int(self.top + self.bottom)

    @property
    def total_horizontal(self) -> int:
        return int(self.left + self.right)


@dataclass(frozen=True)
class OutpaintGeometrySpec:
    window_alignment: int = 16
    internal_canvas_size_hw: Tuple[int, int] = (1088, 1920)
    export_size_hw: Tuple[int, int] = (1080, 1920)
    export_crop: ExportCropRule = field(default_factory=ExportCropRule)
    tile_size_hw: Tuple[int, int] = (512, 512)
    tile_overlap: int = 128
    dynamic_anchor_size: bool = True
    anchor_size: Tuple[int, int, int, int] = (1088, 512, 1088, 512)
    overlap_ratio: Tuple[float, float, float, float] = (0.1, 1.0, -0.1, 1.0)
    relative_position_mode: str = RELATIVE_POSITION_MODE_ANCHOR_TOP_LEFT
    anchor_policy: str = ANCHOR_POLICY_CENTERED_DYNAMIC_SOURCE_WINDOW
    skip_empty_tiles: bool = False

    def __post_init__(self) -> None:
        alignment = int(self.window_alignment)
        internal_h, internal_w = _pair_to_int_tuple(self.internal_canvas_size_hw, name="internal_canvas_size_hw")
        export_h, export_w = _pair_to_int_tuple(self.export_size_hw, name="export_size_hw")
        tile_h, tile_w = _pair_to_int_tuple(self.tile_size_hw, name="tile_size_hw")
        anchor_h0, anchor_h1, anchor_w0, anchor_w1 = _quad_to_int_tuple(self.anchor_size, name="anchor_size")

        if internal_h % alignment != 0 or internal_w % alignment != 0:
            raise ValueError(
                f"internal_canvas_size_hw must stay {alignment}-aligned, got {(internal_h, internal_w)}."
            )
        if tile_h % alignment != 0 or tile_w % alignment != 0:
            raise ValueError(f"tile_size_hw must stay {alignment}-aligned, got {(tile_h, tile_w)}.")
        for endpoint in (anchor_h0, anchor_h1, anchor_w0, anchor_w1):
            if endpoint % alignment != 0:
                raise ValueError(f"anchor_size endpoints must stay {alignment}-aligned, got {self.anchor_size}.")
        if min(anchor_h0, anchor_h1) < tile_h or min(anchor_w0, anchor_w1) < tile_w:
            raise ValueError(
                "anchor_size minimum must stay greater than or equal to tile_size_hw. "
                f"anchor_size={self.anchor_size}, tile_size_hw={self.tile_size_hw}"
            )
        if self.tile_overlap < 0 or self.tile_overlap >= min(tile_h, tile_w):
            raise ValueError(
                f"tile_overlap must be >=0 and smaller than tile size, got {self.tile_overlap} for {self.tile_size_hw}."
            )
        derived_internal = derive_internal_canvas_size_hw(
            (export_h, export_w),
            crop_rule=self.export_crop,
            alignment=alignment,
        )
        if derived_internal != (internal_h, internal_w):
            raise ValueError(
                "internal_canvas_size_hw must match export_size_hw + export_crop. "
                f"expected {derived_internal}, got {(internal_h, internal_w)}."
            )
        if self.relative_position_mode != RELATIVE_POSITION_MODE_ANCHOR_TOP_LEFT:
            raise ValueError(
                "The production DiT path supports only "
                f"{RELATIVE_POSITION_MODE_ANCHOR_TOP_LEFT!r}, got {self.relative_position_mode!r}."
            )

    def to_metadata(self) -> Dict[str, Any]:
        return {
            "geometry_authority": GEOMETRY_AUTHORITY_PATH,
            "window_alignment": int(self.window_alignment),
            "internal_canvas_size_hw": [int(self.internal_canvas_size_hw[0]), int(self.internal_canvas_size_hw[1])],
            "export_size_hw": [int(self.export_size_hw[0]), int(self.export_size_hw[1])],
            "export_crop_rule": self.export_crop.to_dict(),
            "tile_size_hw": [int(self.tile_size_hw[0]), int(self.tile_size_hw[1])],
            "tile_overlap": int(self.tile_overlap),
            "minimum_overlap_hw": [int(self.tile_overlap), int(self.tile_overlap)],
            "dynamic_anchor_size": bool(self.dynamic_anchor_size),
            "anchor_size": [int(value) for value in self.anchor_size],
            "overlap_ratio": [float(value) for value in self.overlap_ratio],
            "relative_position_mode": str(self.relative_position_mode),
            "anchor_policy": str(self.anchor_policy),
            "skip_empty_tiles": bool(self.skip_empty_tiles),
        }


def derive_internal_canvas_size_hw(
    export_size_hw: Sequence[int],
    *,
    crop_rule: ExportCropRule | None = None,
    alignment: int = 16,
) -> Tuple[int, int]:
    export_h, export_w = _pair_to_int_tuple(export_size_hw, name="export_size_hw")
    crop_rule = crop_rule or ExportCropRule()
    internal_h = int(export_h + crop_rule.total_vertical)
    internal_w = int(export_w + crop_rule.total_horizontal)
    if internal_h % alignment != 0 or internal_w % alignment != 0:
        raise ValueError(
            "export_size_hw + export_crop must resolve to an aligned internal canvas. "
            f"export_size_hw={(export_h, export_w)}, crop={crop_rule.to_dict()}, alignment={alignment}, "
            f"derived_internal={(internal_h, internal_w)}"
        )
    return internal_h, internal_w


def format_hw(size_hw: Sequence[int]) -> str:
    height, width = _pair_to_int_tuple(size_hw, name="size_hw")
    return f"{height}x{width}"


DEFAULT_OUTPAINT_GEOMETRY = OutpaintGeometrySpec()


__all__ = [
    "GEOMETRY_AUTHORITY_PATH",
    "RELATIVE_POSITION_MODE_ANCHOR_TOP_LEFT",
    "ANCHOR_POLICY_CENTERED_DYNAMIC_SOURCE_WINDOW",
    "ExportCropRule",
    "OutpaintGeometrySpec",
    "DEFAULT_OUTPAINT_GEOMETRY",
    "derive_internal_canvas_size_hw",
    "format_hw",
]
