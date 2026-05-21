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

THIS_FILE = Path(__file__).resolve()
DIFFSYNTH_ROOT = THIS_FILE.parents[3]
PACKAGE_ROOT = DIFFSYNTH_ROOT / "diffsynth"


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

    return importlib.import_module("diffsynth.pipelines.wan_video_outpaint")


class FakeVAE:
    upsampling_factor = 8

    def encode(self, videos, *, device, tiled=False, tile_size=(34, 34), tile_stride=(18, 16)):
        if not videos:
            raise ValueError("videos must be non-empty")
        batch = len(videos)
        sample = videos[0]
        frames = int(sample.shape[1])
        height = int(sample.shape[2])
        width = int(sample.shape[3])
        latent_t = int((frames - 1) // 4 + 1)
        latent_h = int(height // self.upsampling_factor)
        latent_w = int(width // self.upsampling_factor)
        values = torch.linspace(0.0, 1.0, steps=batch, device=device, dtype=torch.float32).view(batch, 1, 1, 1, 1)
        return values.expand(batch, 16, latent_t, latent_h, latent_w).contiguous()


def _make_video(*, frames: int, height: int, width: int) -> torch.Tensor:
    total = 3 * frames * height * width
    base = torch.arange(total, dtype=torch.uint8)
    return base.view(3, frames, height, width).contiguous()


def _assert(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def run_validation() -> Dict[str, Any]:
    pipeline_mod = _bootstrap_outpaint_modules()
    OutpaintSampleBuilder = pipeline_mod.OutpaintSampleBuilder
    ConditionLatentBuilder = pipeline_mod.ConditionLatentBuilder
    WanVideoOutpaintPipeline = pipeline_mod.WanVideoOutpaintPipeline
    GEOMETRY_AUTHORITY_PATH = pipeline_mod.GEOMETRY_AUTHORITY_PATH

    fake_vae = FakeVAE()
    builder = OutpaintSampleBuilder(
        target_height=64,
        target_width=64,
        num_frames=9,
        window_alignment=16,
        working_height=128,
        working_width=256,
        dynamic_anchor_size=False,
        anchor_size=(96, 96, 160, 160),
        overlap_ratio=(0.5, 0.5, 0.5, 0.5),
        minimum_overlap_hw=(16, 16),
        export_height=128,
        export_width=256,
        geometry_authority=GEOMETRY_AUTHORITY_PATH,
    )
    video = _make_video(frames=9, height=128, width=256)
    sample = builder.build(video, sample_seed=0, input_is_working_clip=True)

    condition_builder = ConditionLatentBuilder(
        vae=fake_vae,
        device=torch.device("cpu"),
        torch_dtype=torch.float32,
        token_patch_size=(1, 2, 2),
    )
    payload = condition_builder.build(
        target_video=sample["target_video"].unsqueeze(0),
        condition_video=sample["condition_video"].unsqueeze(0),
        condition_mask_video=sample["condition_mask_video"].unsqueeze(0),
        timestep=torch.tensor([0.25], dtype=torch.float32),
    )

    _assert(tuple(payload["condition_latents"].shape[2:]) == tuple(payload["condition_mask_latents"].shape[2:]), "latent/mask spatial shapes must match")
    _assert(tuple(payload["unknown_mask_latents"].shape) == tuple(payload["condition_mask_latents"].shape), "unknown mask shape mismatch")
    _assert(payload["condition_mask_tokens"].shape[1] == payload["token_timestep_map"].shape[1], "token timestep map length mismatch")
    _assert(payload["condition_token_roles"].shape == (*payload["condition_mask_tokens"].shape, 3), "condition_token_roles shape mismatch")
    _assert(torch.allclose(payload["condition_token_roles"].sum(dim=-1), torch.ones_like(payload["condition_mask_tokens"])), "condition_token_roles must partition every token")
    _assert(sample["sample_meta"]["relative_position_mode"] == "anchor_top_left_minus_target_top_left", "relative_position_mode drift")
    _assert(sample["sample_meta"]["geometry_authority"] == GEOMETRY_AUTHORITY_PATH, "geometry authority drift")

    pipe = WanVideoOutpaintPipeline(
        device="cpu",
        torch_dtype=torch.float32,
        target_height=64,
        target_width=64,
        num_frames=9,
        working_height=128,
        working_width=256,
        dynamic_anchor_size=False,
        anchor_size=(96, 96, 160, 160),
        overlap_ratio=(0.5, 0.5, 0.5, 0.5),
        tile_overlap=16,
    )
    pipe.apply_runtime_geometry(
        target_height=80,
        target_width=96,
        num_frames=13,
        working_height=160,
        working_width=288,
        dynamic_anchor_size=False,
        anchor_size=(112, 112, 176, 176),
        overlap_ratio=(0.25, 0.25, 0.5, 0.5),
        tile_overlap=32,
    )
    _assert(pipe.target_height == 80 and pipe.target_width == 96, "pipeline geometry state not updated")
    _assert(pipe.sample_builder.target_height == 80 and pipe.sample_builder.target_width == 96, "sample_builder geometry not updated")
    _assert(pipe.sample_builder.working_height == 160 and pipe.sample_builder.working_width == 288, "sample_builder working canvas not updated")
    _assert(pipe.round_tile_helper.tile_height == 80 and pipe.round_tile_helper.tile_width == 96, "round_tile_helper tile size not updated")
    _assert(pipe.round_tile_helper.default_overlap == 32, "round_tile_helper overlap not updated")
    _assert(pipe.sample_builder.geometry_authority == GEOMETRY_AUTHORITY_PATH, "geometry authority path not preserved")

    return {
        "tool": str(THIS_FILE),
        "pass": True,
        "sample_meta_keys": sorted(sample["sample_meta"].keys())[:12],
        "condition_latents_shape": list(payload["condition_latents"].shape),
        "condition_mask_tokens_shape": list(payload["condition_mask_tokens"].shape),
        "condition_token_roles_shape": list(payload["condition_token_roles"].shape),
        "token_timestep_map_shape": list(payload["token_timestep_map"].shape),
        "runtime_geometry_authority": pipe.sample_builder.geometry_authority,
        "runtime_geometry_updates": {
            "pipeline_target_hw": [pipe.target_height, pipe.target_width],
            "sample_builder_target_hw": [pipe.sample_builder.target_height, pipe.sample_builder.target_width],
            "sample_builder_working_hw": [pipe.sample_builder.working_height, pipe.sample_builder.working_width],
            "round_tile_helper_target_hw": [pipe.round_tile_helper.tile_height, pipe.round_tile_helper.tile_width],
            "round_tile_helper_overlap": pipe.round_tile_helper.default_overlap,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Deterministic smoke test for sample builder -> condition builder continuity.")
    parser.add_argument("--pretty", action="store_true", help="Pretty-print the validation JSON.")
    args = parser.parse_args()

    result = run_validation()
    if args.pretty:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
