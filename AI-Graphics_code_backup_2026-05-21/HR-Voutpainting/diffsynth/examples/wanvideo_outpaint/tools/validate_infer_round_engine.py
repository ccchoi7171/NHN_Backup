from __future__ import annotations

import argparse
import importlib
import json
import sys
import types
from pathlib import Path
from typing import Any, Dict

import torch
import torch.nn as nn
from PIL import Image

THIS_FILE = Path(__file__).resolve()
DIFFSYNTH_ROOT = THIS_FILE.parents[3]
PACKAGE_ROOT = DIFFSYNTH_ROOT / "diffsynth"
if str(DIFFSYNTH_ROOT) not in sys.path:
    sys.path.insert(0, str(DIFFSYNTH_ROOT))


def _install_package_stub(name: str, path: Path) -> None:
    if name in sys.modules:
        return
    module = types.ModuleType(name)
    module.__path__ = [str(path)]
    sys.modules[name] = module


def _bootstrap_outpaint_modules():
    _install_package_stub("diffsynth", PACKAGE_ROOT)
    _install_package_stub("diffsynth.core", PACKAGE_ROOT / "core")
    _install_package_stub("diffsynth.core.device", PACKAGE_ROOT / "core" / "device")
    _install_package_stub("diffsynth.diffusion", PACKAGE_ROOT / "diffusion")
    _install_package_stub("diffsynth.models", PACKAGE_ROOT / "models")
    _install_package_stub("diffsynth.pipelines", PACKAGE_ROOT / "pipelines")

    npu_mod = types.ModuleType("diffsynth.core.device.npu_compatible_device")
    npu_mod.get_device_type = lambda: "cpu"
    sys.modules[npu_mod.__name__] = npu_mod

    gradient_mod = types.ModuleType("diffsynth.core.gradient")
    gradient_mod.gradient_checkpoint_forward = lambda model, use_gradient_checkpointing, use_gradient_checkpointing_offload, *args, **kwargs: model(*args, **kwargs)
    sys.modules[gradient_mod.__name__] = gradient_mod

    base_pipeline_mod = types.ModuleType("diffsynth.diffusion.base_pipeline")

    class BasePipeline:
        def __init__(self, *, device="cpu", torch_dtype=torch.float32, **kwargs):
            self.device = torch.device(device)
            self.torch_dtype = torch_dtype
            for key, value in kwargs.items():
                setattr(self, key, value)

        def generate_noise(self, shape, *, seed, rand_device="cpu", device=None, torch_dtype=None):
            generator = torch.Generator(device=rand_device)
            generator.manual_seed(int(seed))
            return torch.randn(shape, generator=generator, device=device or self.device, dtype=torch_dtype or self.torch_dtype)

    base_pipeline_mod.BasePipeline = BasePipeline
    sys.modules[base_pipeline_mod.__name__] = base_pipeline_mod

    flow_match_mod = types.ModuleType("diffsynth.diffusion.flow_match")

    class FlowMatchScheduler:
        num_train_timesteps = 4

        def __init__(self, *_args, **_kwargs):
            self.timesteps = torch.linspace(1.0, 0.25, steps=self.num_train_timesteps, dtype=torch.float32)
            self.linear_timesteps_weights = torch.ones_like(self.timesteps)

        def set_timesteps(self, num_inference_steps, training=False, denoising_strength=1.0, shift=1.0):
            _ = (training, denoising_strength, shift)
            steps = max(1, int(num_inference_steps))
            self.timesteps = torch.linspace(1.0, 0.25, steps=steps, dtype=torch.float32)
            self.linear_timesteps_weights = torch.ones_like(self.timesteps)

        def add_noise(self, latents, noise, timestep):
            return latents + noise * float(timestep.reshape(-1)[0].item())

        def training_weight(self, timestep):
            return torch.ones_like(timestep, dtype=torch.float32)

        def training_target(self, input_latents, noise, timestep):
            _ = timestep
            return noise

        def step(self, noise_pred, timestep, current_latents):
            _ = timestep
            return current_latents - 0.1 * noise_pred

    flow_match_mod.FlowMatchScheduler = FlowMatchScheduler
    sys.modules[flow_match_mod.__name__] = flow_match_mod

    wan_dit_mod = types.ModuleType("diffsynth.models.wan_video_dit")

    class WanModel(nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()

    def sinusoidal_embedding_1d(dim: int, position: torch.Tensor) -> torch.Tensor:
        if dim % 2 != 0:
            raise ValueError(f"sinusoidal_embedding_1d expects even dim, got {dim}")
        position = position.to(torch.float32)
        half = dim // 2
        frequencies = torch.pow(torch.tensor(10000.0), -torch.arange(half, dtype=torch.float32) / max(half, 1))
        angles = torch.outer(position.reshape(-1), frequencies)
        return torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1)

    wan_dit_mod.WanModel = WanModel
    wan_dit_mod.sinusoidal_embedding_1d = sinusoidal_embedding_1d
    sys.modules[wan_dit_mod.__name__] = wan_dit_mod

    pipeline_mod = importlib.import_module("diffsynth.pipelines.wan_video_outpaint")
    layout_mod = importlib.import_module("diffsynth.models.wan_video_outpaint_layout")
    infer_support = importlib.import_module("examples.wanvideo_outpaint.inference.infer_support")
    infer_rounds = importlib.import_module("examples.wanvideo_outpaint.inference.infer_rounds")
    return pipeline_mod, layout_mod, infer_support, infer_rounds


class FakeVAE:
    upsampling_factor = 8

    def encode(self, videos, *, device, tiled=False, tile_size=(34, 34), tile_stride=(18, 16)):
        batch = len(videos)
        sample = videos[0]
        frames = int(sample.shape[1])
        height = int(sample.shape[2])
        width = int(sample.shape[3])
        latent_t = int((frames - 1) // 4 + 1)
        latent_h = int(height // self.upsampling_factor)
        latent_w = int(width // self.upsampling_factor)
        out = torch.zeros((batch, 16, latent_t, latent_h, latent_w), device=device, dtype=torch.float32)
        for batch_index in range(batch):
            out[batch_index] = float(batch_index + 1)
        return out

    def decode(self, latents, *, device, tiled=False, tile_size=(34, 34), tile_stride=(18, 16)):
        batch, _, latent_t, latent_h, latent_w = latents.shape
        frames = int((latent_t - 1) * 4 + 1)
        height = int(latent_h * self.upsampling_factor)
        width = int(latent_w * self.upsampling_factor)
        return torch.zeros((batch, 3, frames, height, width), device=device, dtype=torch.float32)


class FakeLayoutEncoder:
    def __call__(self, *, anchor_video=None, return_dict=False, **kwargs):
        if anchor_video is None:
            raise ValueError("anchor_video is required")
        batch = int(anchor_video.shape[0])
        tokens = torch.zeros((batch, 64, 1536), device=anchor_video.device, dtype=torch.float32)
        spatial_fine = torch.zeros((batch, 48, 1536), device=anchor_video.device, dtype=torch.float32)
        spatial_coarse = torch.zeros((batch, 12, 1536), device=anchor_video.device, dtype=torch.float32)
        if not return_dict:
            return tokens
        return {
            "layout_tokens_pre_rre": tokens,
            "layout_spatial_fine_tokens": spatial_fine,
            "layout_spatial_coarse_tokens": spatial_coarse,
            "layout_spatial_grid_hw": (4, 4),
        }


class FakeScheduler:
    def __init__(self):
        self.timesteps = torch.tensor([], dtype=torch.float32)

    def set_timesteps(self, num_inference_steps: int, denoising_strength: float = 1.0, shift: float = 1.0):
        _ = (denoising_strength, shift)
        self.timesteps = torch.linspace(1.0, 0.5, steps=max(1, int(num_inference_steps)), dtype=torch.float32)

    def step(self, noise_pred: torch.Tensor, timestep: torch.Tensor, current_latents: torch.Tensor) -> torch.Tensor:
        del timestep
        return current_latents - 0.1 * noise_pred


def _assert(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def _make_source_video(*, frames: int, height: int, width: int) -> torch.Tensor:
    return torch.zeros((3, frames, height, width), dtype=torch.float32)


def _attach_fake_runtime(pipe, *, ConditionLatentBuilder, RREEncoder, RREFusion) -> None:
    pipe.vae = FakeVAE()
    pipe.seam_sync_strength = 0.5
    pipe.condition_builder = ConditionLatentBuilder(
        vae=pipe.vae,
        device=pipe.device,
        torch_dtype=pipe.torch_dtype,
        token_patch_size=(1, 2, 2),
    )
    pipe.layout_encoder = FakeLayoutEncoder()
    pipe.rre_encoder = RREEncoder(dim=1536)
    pipe.rre_fusion = RREFusion(dim=1536)
    pipe.scheduler = FakeScheduler()
    pipe.predict_noise = lambda *, latents, **kwargs: torch.zeros_like(latents)
    pipe.vae_output_to_video = lambda decoded: [
        Image.fromarray(torch.zeros((int(decoded.shape[-2]), int(decoded.shape[-1]), 3), dtype=torch.uint8).numpy())
        for _ in range(int(decoded.shape[2]))
    ]


def run_validation() -> Dict[str, Any]:
    pipeline_mod, layout_mod, infer_support_mod, infer_rounds_mod = _bootstrap_outpaint_modules()
    ConditionLatentBuilder = pipeline_mod.ConditionLatentBuilder
    RoundTileInferenceHelper = pipeline_mod.RoundTileInferenceHelper
    WanVideoOutpaintPipeline = pipeline_mod.WanVideoOutpaintPipeline
    WindowRect = pipeline_mod.WindowRect
    RREEncoder = layout_mod.RREEncoder
    RREFusion = layout_mod.RREFusion
    infer_support_mod.ModelConfig = object
    infer_support_mod.ConditionLatentBuilder = ConditionLatentBuilder
    infer_support_mod.RoundTileInferenceHelper = RoundTileInferenceHelper
    infer_support_mod.WanVideoOutpaintPipeline = WanVideoOutpaintPipeline
    infer_support_mod.WindowRect = WindowRect
    DistributedState = infer_support_mod.DistributedState
    build_full_canvas_condition_builder = infer_support_mod.build_full_canvas_condition_builder
    window_from_dict = infer_support_mod.window_from_dict
    build_round_static_state = infer_rounds_mod.build_round_static_state
    run_round = infer_rounds_mod.run_round

    pipe = WanVideoOutpaintPipeline(
        device="cpu",
        torch_dtype=torch.float32,
        target_height=64,
        target_width=64,
        num_frames=9,
        working_height=128,
        working_width=128,
        dynamic_anchor_size=False,
        anchor_size=(96, 96, 96, 96),
        overlap_ratio=(0.5, 0.5, 0.5, 0.5),
        tile_overlap=16,
    )
    _attach_fake_runtime(
        pipe,
        ConditionLatentBuilder=ConditionLatentBuilder,
        RREEncoder=RREEncoder,
        RREFusion=RREFusion,
    )

    helper = RoundTileInferenceHelper(
        tile_height=64,
        tile_width=64,
        window_alignment=16,
        latent_downsample=8,
        default_overlap=16,
    )
    dist_state = DistributedState(rank=0, local_rank=0, world_size=1, device="cpu", is_main_process=False)
    source_video = _make_source_video(frames=9, height=96, width=96)

    fit = helper.fit_video_inside_canvas(source_video, canvas_height=128, canvas_width=128)
    tile_windows = helper.generate_tile_windows(canvas_height=128, canvas_width=128, overlap=16)
    anchor_rect = window_from_dict(fit["meta"]["placed_window"])
    shared_layout_source, tile_states = build_round_static_state(
        pipe,
        helper,
        fit["canvas_video"],
        fit["known_mask_video"],
        anchor_rect,
        tile_windows,
        skip_empty_tiles=False,
    )
    _assert(len(tile_states) == len(tile_windows), "every tile should produce a static state in the synthetic smoke")
    _assert(tuple(shared_layout_source.layout_tokens_pre_rre.shape) == (1, 64, 1536), "shared layout token shape drift")
    _assert(tuple(shared_layout_source.layout_spatial_fine_tokens.shape) == (1, 48, 1536), "shared spatial fine shape drift")
    _assert(tuple(shared_layout_source.layout_spatial_coarse_tokens.shape) == (1, 12, 1536), "shared spatial coarse shape drift")
    _assert(tuple(shared_layout_source.layout_spatial_grid_hw) == (4, 4), "shared spatial grid drift")
    expected_role_shape = (*tile_states[0].condition_mask_tokens.shape, 3)
    _assert(tuple(tile_states[0].condition_token_roles.shape) == expected_role_shape, "tile role-token shape drift")

    full_canvas_builder = build_full_canvas_condition_builder(
        pipe,
        128,
        128,
        tiled=False,
        tile_size=(34, 34),
        tile_stride=(18, 16),
    )
    full_known_payload = full_canvas_builder.build(
        target_video=fit["canvas_video"].unsqueeze(0),
        condition_video=(fit["canvas_video"] * fit["known_mask_video"]).unsqueeze(0),
        condition_mask_video=fit["known_mask_video"].unsqueeze(0),
    )
    latent_shape = tuple(full_known_payload["input_latents"].shape)
    tile_latent = torch.ones_like(tile_states[0].condition_latents)
    synced_latents = helper.synchronize_overlap_latents(
        [tile_latent.clone() for _ in tile_windows],
        tile_windows,
        canvas_latent_shape=latent_shape,
        unknown_mask_latents=[state.unknown_mask_latents for state in tile_states],
        seam_sync_strength=0.5,
    )
    _assert(len(synced_latents) == len(tile_windows), "seam sync must preserve tile count")
    merged_latents = helper.merge_latent_tiles([tile_latent for _ in tile_windows], tile_windows, latent_shape)
    reclamped = helper.reclamp_known_region(
        merged_latents,
        full_known_payload["condition_latents"],
        full_known_payload["condition_mask_latents"],
    )
    known_region = (full_known_payload["condition_mask_latents"] > 0.5).expand_as(reclamped)
    _assert(torch.allclose(reclamped[known_region], full_known_payload["condition_latents"].expand_as(reclamped)[known_region]), "known-region reclamp drift")

    decoded_video, round_meta = run_round(
        pipe,
        helper,
        source_video,
        dist_state=dist_state,
        canvas_height=128,
        canvas_width=128,
        prompt_context=torch.zeros((1, 4, 8), dtype=torch.float32),
        negative_context=None,
        cfg_scale=1.0,
        seed=0,
        overlap=16,
        tile_batch_size=2,
        num_inference_steps=1,
        sigma_shift=1.0,
        skip_empty_tiles=False,
        use_gradient_checkpointing=False,
        use_gradient_checkpointing_offload=False,
        vae_tiled=False,
        vae_tile_size=(34, 34),
        vae_tile_stride=(18, 16),
    )
    _assert(len(decoded_video) == 9, "decoded video frame count drift")
    _assert(round_meta["tile_merge_policy"] == "gaussian_weighted_normalized_after_tile_step", "gaussian merge policy drift")

    return {
        "tool": str(THIS_FILE),
        "pass": True,
        "canvas_fit_hw": fit["meta"]["canvas_size_hw"],
        "placed_window": fit["meta"]["placed_window"],
        "tile_count": len(tile_windows),
        "tile_state_count": len(tile_states),
        "layout_tokens_pre_rre_shape": list(shared_layout_source.layout_tokens_pre_rre.shape),
        "layout_spatial_fine_shape": list(shared_layout_source.layout_spatial_fine_tokens.shape),
        "layout_spatial_coarse_shape": list(shared_layout_source.layout_spatial_coarse_tokens.shape),
        "layout_spatial_grid_hw": list(shared_layout_source.layout_spatial_grid_hw),
        "condition_token_roles_shape": list(tile_states[0].condition_token_roles.shape),
        "latent_shape": list(latent_shape),
        "tile_merge_policy": round_meta["tile_merge_policy"],
        "known_region_reclamp_applied": True,
        "decoded_frame_count": len(decoded_video),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Deterministic smoke test for the infer round engine integration path.")
    parser.add_argument("--pretty", action="store_true", help="Pretty-print the validation JSON.")
    args = parser.parse_args()

    result = run_validation()
    if args.pretty:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
