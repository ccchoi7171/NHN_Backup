from __future__ import annotations

import torch

from HRVO.data.global_lf_builder import GlobalLFBuilder


class InferenceLFProjector:
    def __init__(self):
        self.builder = GlobalLFBuilder()

    def project(self, vace_video: torch.Tensor, lf_mode: str) -> torch.Tensor:
        return self.builder.build_full_canvas(vace_video, mode=lf_mode)
