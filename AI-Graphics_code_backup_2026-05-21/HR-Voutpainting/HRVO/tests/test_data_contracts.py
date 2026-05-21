from __future__ import annotations

import torch

from HRVO.common import CANVAS_HW, TARGET_HW
from HRVO.data.global_lf_builder import GlobalLFBuilder
from HRVO.data.sample_builder import SampleBuilder


def test_sample_builder_geometry_and_masks():
    video = torch.randn(3, 81, CANVAS_HW[0], CANVAS_HW[1])
    builder = SampleBuilder(lf_mode="gaussian_sigma40", num_frames=81)
    sample = builder.build(video, caption="test", video_path="dummy.mp4").to_dict()

    assert sample["target_video"].shape == (3, 81, TARGET_HW[0], TARGET_HW[1])
    assert sample["known_mask_video"].shape == (1, 81, TARGET_HW[0], TARGET_HW[1])
    assert sample["unknown_mask_video"].shape == (1, 81, TARGET_HW[0], TARGET_HW[1])
    assert torch.allclose(sample["known_mask_video"] + sample["unknown_mask_video"], torch.ones_like(sample["known_mask_video"]))
    meta = sample["meta"]
    assert meta["overlap_w"] >= 128 or meta["overlap_h"] >= 128
    for rect_key in ("target_rect", "anchor_rect", "global_lf_rect"):
        rect = meta[rect_key]
        assert rect["top"] % 16 == 0
        assert rect["left"] % 16 == 0
        assert rect["height"] % 16 == 0
        assert rect["width"] % 16 == 0


def test_global_lf_builder_modes():
    video = torch.randn(3, 81, CANVAS_HW[0], CANVAS_HW[1])
    builder = GlobalLFBuilder()
    for mode in ["resize_only", "gaussian_sigma40", "downup_60x34"]:
        bundle = builder.build(video, target_rect=type("R", (), {"top": 0, "left": 0, "bottom": 512, "right": 512, "height": 512, "width": 512})(), mode=mode)
        assert bundle.full_canvas_video.shape == (3, 81, CANVAS_HW[0], CANVAS_HW[1])
        assert bundle.crop_video.shape == (3, 81, 512, 512)
