from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from einops import rearrange

from .wan_video_outpaint import (
    _batch_videos_for_vae,
    _ensure_batched_mask,
    _ensure_batched_video,
    _validate_known_unknown_semantics,
)


class ConditionLatentBuilder:
    """pixel-space condition -> Wan latent-space conditioning builder."""

    def __init__(
        self,
        vae: Any,
        device: Union[str, torch.device],
        torch_dtype: torch.dtype,
        latent_size: Tuple[int, int, int] = (21, 64, 64),
        token_patch_size: Tuple[int, int, int] = (1, 2, 2),
        tiled: bool = False,
        tile_size: Tuple[int, int] = (34, 34),
        tile_stride: Tuple[int, int] = (18, 16),
    ):
        self.vae = vae
        self.device = device
        self.torch_dtype = torch_dtype
        self.latent_size = latent_size
        self.token_patch_size = token_patch_size
        self.tiled = tiled
        self.tile_size = tile_size
        self.tile_stride = tile_stride

    def _encode_video(
        self,
        video: torch.Tensor,
        *,
        timing_recorder: Optional[Callable[[str, float], None]] = None,
        timing_section: Optional[str] = None,
    ) -> torch.Tensor:
        _ = (timing_recorder, timing_section)
        if self.vae is None:
            raise RuntimeError("ConditionLatentBuilder requires an attached Wan VAE.")
        batch_video = _ensure_batched_video(video).to(dtype=self.torch_dtype)
        with torch.no_grad():
            latents = self.vae.encode(
                _batch_videos_for_vae(batch_video),
                device=self.device,
                tiled=self.tiled,
                tile_size=self.tile_size,
                tile_stride=self.tile_stride,
            )
            latents = latents.to(dtype=self.torch_dtype, device=self.device)
        return latents.detach()

    def _downsample_mask_to_latents(self, condition_mask_video: torch.Tensor, latent_shape: Tuple[int, int, int]) -> torch.Tensor:
        mask = _ensure_batched_mask(condition_mask_video).to(dtype=torch.float32, device=self.device)
        mask = F.interpolate(mask, size=latent_shape, mode="nearest")
        _validate_known_unknown_semantics(mask, name="condition_mask_latents")
        return mask.to(dtype=self.torch_dtype, device=self.device)

    def _pool_latent_mask_to_tokens(self, condition_mask_latents: torch.Tensor, *, reduction: str) -> torch.Tensor:
        pt, ph, pw = self.token_patch_size
        b, _, t, h, w = condition_mask_latents.shape
        if t % pt != 0 or h % ph != 0 or w % pw != 0:
            raise ValueError(
                f"Latent mask shape {(t, h, w)} is incompatible with token patch size {self.token_patch_size}."
            )
        token_patches = rearrange(
            condition_mask_latents,
            "b c (t pt) (h ph) (w pw) -> b (t h w) (c pt ph pw)",
            pt=pt,
            ph=ph,
            pw=pw,
        )
        if reduction == "mean":
            token_mask = token_patches.mean(dim=-1)
        elif reduction == "max":
            token_mask = token_patches.amax(dim=-1)
        else:
            raise ValueError(f"Unsupported token-mask reduction: {reduction!r}")
        return token_mask

    def latent_mask_to_token_mask(self, condition_mask_latents: torch.Tensor) -> torch.Tensor:
        token_mask = self._pool_latent_mask_to_tokens(condition_mask_latents, reduction="mean")
        rounded = token_mask.round()
        if not torch.allclose(token_mask, rounded, atol=1e-4):
            raise ValueError(
                "condition_mask_tokens contains partial tokens. This usually means window alignment or mask downsampling is wrong."
            )
        return rounded.to(dtype=self.torch_dtype, device=self.device)

    def latent_mask_to_token_mask_max(self, condition_mask_latents: torch.Tensor) -> torch.Tensor:
        token_mask = self._pool_latent_mask_to_tokens(condition_mask_latents, reduction="max")
        rounded = token_mask.round()
        if not torch.allclose(token_mask, rounded, atol=1e-4):
            raise ValueError(
                "binary token role mask contains partial values. This usually means role-mask construction drifted."
            )
        return rounded.to(dtype=self.torch_dtype, device=self.device)

    def build_condition_token_roles(
        self,
        condition_mask_latents: torch.Tensor,
        unknown_mask_latents: torch.Tensor,
        condition_mask_tokens: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        known_latents = condition_mask_latents.to(dtype=torch.float32)
        unknown_latents = unknown_mask_latents.to(dtype=torch.float32)
        neighbor_known = F.max_pool3d(known_latents, kernel_size=(1, 3, 3), stride=1, padding=(0, 1, 1))
        neighbor_unknown = F.max_pool3d(unknown_latents, kernel_size=(1, 3, 3), stride=1, padding=(0, 1, 1))
        seam_mask_latents = (neighbor_known * neighbor_unknown).round().to(dtype=self.torch_dtype, device=self.device)

        seam_mask_tokens = self.latent_mask_to_token_mask_max(seam_mask_latents)
        unknown_mask_tokens = self.latent_mask_to_token_mask(unknown_mask_latents)
        known_mask_tokens = condition_mask_tokens.to(dtype=self.torch_dtype, device=self.device)

        known_role_tokens = torch.clamp(known_mask_tokens - seam_mask_tokens, min=0.0, max=1.0)
        unknown_role_tokens = torch.clamp(unknown_mask_tokens - seam_mask_tokens, min=0.0, max=1.0)
        condition_token_roles = torch.stack(
            [known_role_tokens, seam_mask_tokens, unknown_role_tokens],
            dim=-1,
        )
        role_sums = condition_token_roles.sum(dim=-1)
        if not torch.allclose(role_sums, torch.ones_like(role_sums), atol=1e-4):
            raise ValueError("condition_token_roles must form an exclusive known/seam/unknown partition.")

        return {
            "seam_mask_latents": seam_mask_latents,
            "known_mask_tokens": known_mask_tokens,
            "seam_mask_tokens": seam_mask_tokens,
            "unknown_mask_tokens": unknown_mask_tokens,
            "condition_token_roles": condition_token_roles.to(dtype=self.torch_dtype, device=self.device),
        }

    @staticmethod
    def build_token_timestep_map(condition_mask_tokens: torch.Tensor, timestep: Union[torch.Tensor, float, int]) -> torch.Tensor:
        if not isinstance(condition_mask_tokens, torch.Tensor):
            raise TypeError("condition_mask_tokens must be a torch.Tensor")
        batch_size = condition_mask_tokens.shape[0]
        if not isinstance(timestep, torch.Tensor):
            timestep = torch.tensor([float(timestep)], device=condition_mask_tokens.device, dtype=condition_mask_tokens.dtype)
        timestep = timestep.to(device=condition_mask_tokens.device, dtype=condition_mask_tokens.dtype)
        if timestep.ndim == 0:
            timestep = timestep.unsqueeze(0)
        if timestep.shape[0] == 1 and batch_size > 1:
            timestep = timestep.expand(batch_size)
        if timestep.shape[0] != batch_size:
            raise ValueError(f"timestep batch={timestep.shape[0]} does not match condition_mask_tokens batch={batch_size}.")

        unknown_mask_tokens = 1.0 - condition_mask_tokens
        return unknown_mask_tokens * timestep.view(batch_size, 1)

    def build(
        self,
        target_video: torch.Tensor,
        condition_video: torch.Tensor,
        condition_mask_video: torch.Tensor,
        timestep: Optional[Union[torch.Tensor, float, int]] = None,
        timing_recorder: Optional[Callable[[str, float], None]] = None,
    ) -> Dict[str, torch.Tensor]:
        _ = timing_recorder
        target_latents = self._encode_video(target_video)
        condition_latents_raw = self._encode_video(condition_video)
        condition_mask_latents = self._downsample_mask_to_latents(condition_mask_video, target_latents.shape[2:])

        condition_latents = condition_latents_raw * condition_mask_latents
        unknown_mask_latents = 1.0 - condition_mask_latents
        condition_mask_tokens = self.latent_mask_to_token_mask(condition_mask_latents)
        role_outputs = self.build_condition_token_roles(
            condition_mask_latents=condition_mask_latents,
            unknown_mask_latents=unknown_mask_latents,
            condition_mask_tokens=condition_mask_tokens,
        )

        outputs = {
            "input_latents": target_latents,
            "target_latents": target_latents,
            "condition_latents": condition_latents,
            "condition_latents_raw": condition_latents_raw,
            "condition_mask_latents": condition_mask_latents,
            "unknown_mask_latents": unknown_mask_latents,
            "condition_mask_tokens": condition_mask_tokens,
            **role_outputs,
        }
        if timestep is not None:
            outputs["token_timestep_map"] = self.build_token_timestep_map(condition_mask_tokens, timestep)
        return outputs


__all__ = ["ConditionLatentBuilder"]
