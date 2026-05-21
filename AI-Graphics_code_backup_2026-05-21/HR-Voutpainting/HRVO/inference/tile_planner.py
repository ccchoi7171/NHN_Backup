from __future__ import annotations

from dataclasses import dataclass

from HRVO.common import CANVAS_HW, Rect, TARGET_HW, centered_source_rect


@dataclass
class TilePlan:
    rect: Rect
    order: int
    distance: float


class GridTilePlanner:
    def __init__(self, canvas_hw: tuple[int, int] = CANVAS_HW, tile_hw: tuple[int, int] = TARGET_HW, overlap: int = 128):
        self.canvas_hw = canvas_hw
        self.tile_hw = tile_hw
        self.overlap = overlap
        self.stride_h = tile_hw[0] - overlap
        self.stride_w = tile_hw[1] - overlap

    def _axis_positions(self, length: int, tile: int, stride: int) -> list[int]:
        positions = [0]
        while positions[-1] + tile < length:
            next_pos = min(positions[-1] + stride, length - tile)
            if next_pos == positions[-1]:
                break
            positions.append(next_pos)
        return positions

    def plan(self, seed_rect: Rect | None = None) -> list[TilePlan]:
        seed_rect = seed_rect or centered_source_rect()
        ys = self._axis_positions(self.canvas_hw[0], self.tile_hw[0], self.stride_h)
        xs = self._axis_positions(self.canvas_hw[1], self.tile_hw[1], self.stride_w)
        seed_center_y, seed_center_x = seed_rect.center_yx
        tiles: list[TilePlan] = []
        for y in ys:
            for x in xs:
                rect = Rect(top=y, left=x, height=self.tile_hw[0], width=self.tile_hw[1])
                if rect == seed_rect:
                    continue
                cy, cx = rect.center_yx
                dist = abs(cy - seed_center_y) + abs(cx - seed_center_x)
                tiles.append(TilePlan(rect=rect, order=0, distance=dist))
        tiles.sort(key=lambda item: (item.distance, item.rect.top, item.rect.left))
        for idx, tile in enumerate(tiles):
            tile.order = idx
        return tiles
