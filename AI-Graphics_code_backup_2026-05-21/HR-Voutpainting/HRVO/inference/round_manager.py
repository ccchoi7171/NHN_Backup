from __future__ import annotations

import torch

from HRVO.common import CANVAS_HW, Rect, centered_source_rect
from HRVO.inference.merge import CanvasAccumulator


class RoundManager:
    def __init__(self, source_video: torch.Tensor, source_rect: Rect | None = None):
        self.source_rect = source_rect or centered_source_rect()
        self.source_canvas = torch.zeros((3, source_video.shape[1], CANVAS_HW[0], CANVAS_HW[1]), dtype=source_video.dtype, device=source_video.device)
        self.source_canvas[:, :, self.source_rect.top:self.source_rect.bottom, self.source_rect.left:self.source_rect.right] = source_video
        hard_known = torch.zeros((1, source_video.shape[1], CANVAS_HW[0], CANVAS_HW[1]), dtype=source_video.dtype, device=source_video.device)
        hard_known[:, :, self.source_rect.top:self.source_rect.bottom, self.source_rect.left:self.source_rect.right] = 1.0
        self.accumulator = CanvasAccumulator(source_canvas=self.source_canvas, hard_known_mask=hard_known)

    def current_canvas(self) -> torch.Tensor:
        return self.accumulator.current_canvas()

    def current_known_mask(self) -> torch.Tensor:
        return self.accumulator.current_known_mask()

    def apply_generated_tile(self, tile_video: torch.Tensor, target_rect: Rect, tile_unknown_mask: torch.Tensor) -> None:
        self.accumulator.apply_tile(tile_video=tile_video, rect=target_rect, tile_unknown_mask=tile_unknown_mask)
