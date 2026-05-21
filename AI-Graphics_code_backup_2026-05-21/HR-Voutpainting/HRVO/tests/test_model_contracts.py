from __future__ import annotations

import torch

from HRVO.common import Rect
from HRVO.models.wan_outpaint_model import CAAInjectedBlock, HRVOCAAConfig, HRVOWanOutpaintModel, collect_frozen_vs_trainable
from HRVO.common import ensure_diffsynth_on_path

ensure_diffsynth_on_path()
import diffsynth.models.wan_video_dit as wan_dit  # type: ignore  # noqa: E402
from diffsynth.models.wan_video_dit import WanModel  # type: ignore  # noqa: E402

wan_dit.FLASH_ATTN_2_AVAILABLE = False
wan_dit.FLASH_ATTN_3_AVAILABLE = False
wan_dit.SAGE_ATTN_AVAILABLE = False


def build_toy_wan() -> WanModel:
    return WanModel(
        dim=192,
        in_dim=16,
        ffn_dim=768,
        out_dim=16,
        text_dim=32,
        freq_dim=64,
        eps=1e-6,
        patch_size=(1, 2, 2),
        num_heads=6,
        num_layers=6,
        has_image_input=False,
        enable_layout_attn=False,
    )


def test_hrvo_model_shape_and_freeze_contract():
    base = build_toy_wan()
    model = HRVOWanOutpaintModel(base_model=base, config=HRVOCAAConfig(canvas_layers=(1, 3), attention_inner_dim=48))
    assert isinstance(model.base_model.blocks[1], CAAInjectedBlock)
    assert isinstance(model.base_model.blocks[3], CAAInjectedBlock)
    frozen, trainable = collect_frozen_vs_trainable(model)
    assert any("anchor_encoder" in name for name in trainable)
    assert any("lf_encoder" in name for name in trainable)
    assert any("base_model.patch_embedding.weight" in name for name in frozen)

    noisy = torch.randn(1, 16, 3, 8, 8)
    masked = torch.randn(1, 16, 3, 8, 8)
    mask = torch.randint(0, 2, (1, 1, 3, 8, 8)).float()
    anchor = torch.randn(1, 16, 3, 10, 10)
    lf = torch.randn(1, 16, 3, 8, 8)
    context = torch.randn(1, 12, 32)
    timestep = torch.tensor([500.0])
    target_pos = torch.tensor([[0.0, 0.0, 64.0, 64.0]])
    anchor_pos = torch.tensor([[0.0, 0.0, 80.0, 80.0]])
    lf_pos = target_pos.clone()
    rel = torch.randn(1, 6)
    out = model(
        noisy_target_latent=noisy,
        masked_target_latent=masked,
        binary_mask_latent=mask,
        anchor_latent=anchor,
        global_lf_latent=lf,
        context=context,
        timestep=timestep,
        target_pos=target_pos,
        anchor_pos=anchor_pos,
        global_lf_pos=lf_pos,
        anchor_relative_position=rel,
        lf_relative_position=rel,
    )
    assert out.shape == noisy.shape
