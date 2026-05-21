from __future__ import annotations

import torch

from HRVO.common import CANVAS_HW, Rect, gaussian_weight_map, paste_video


class CanvasAccumulator:
    def __init__(self, source_canvas: torch.Tensor, hard_known_mask: torch.Tensor):
        self.source_canvas = source_canvas.clone()
        self.hard_known_mask = hard_known_mask.clone()
        self.value_sum = torch.zeros_like(source_canvas)
        self.weight_sum = torch.zeros((1, source_canvas.shape[1], source_canvas.shape[2], source_canvas.shape[3]), dtype=source_canvas.dtype, device=source_canvas.device)

    def current_canvas(self) -> torch.Tensor:
        generated = torch.where(
            self.weight_sum > 0,
            self.value_sum / self.weight_sum.clamp_min(1e-6),
            torch.zeros_like(self.value_sum),
        )
        return self.hard_known_mask * self.source_canvas + (1.0 - self.hard_known_mask) * torch.where(self.weight_sum > 0, generated, self.source_canvas)

    def current_known_mask(self) -> torch.Tensor:
        generated = (self.weight_sum > 0).float()
        return torch.clamp(self.hard_known_mask + generated, 0.0, 1.0)

    def apply_tile(self, tile_video: torch.Tensor, rect: Rect, tile_unknown_mask: torch.Tensor) -> None:
        h, w = rect.height, rect.width
        weight = gaussian_weight_map((h, w)).to(device=tile_video.device, dtype=tile_video.dtype)
        weight = weight.unsqueeze(0).unsqueeze(0).repeat(1, tile_video.shape[1], 1, 1)
        update_mask = tile_unknown_mask.to(dtype=tile_video.dtype, device=tile_video.device) * (1.0 - self.hard_known_mask[:, :, rect.top:rect.bottom, rect.left:rect.right])
        weight = weight * update_mask
        self.value_sum[:, :, rect.top:rect.bottom, rect.left:rect.right] += tile_video * weight
        self.weight_sum[:, :, rect.top:rect.bottom, rect.left:rect.right] += weight
