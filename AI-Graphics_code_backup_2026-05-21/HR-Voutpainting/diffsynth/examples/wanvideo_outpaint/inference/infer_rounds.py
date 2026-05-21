from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from PIL import Image
from tqdm import tqdm

from diffsynth.pipelines.wan_video_outpaint_geometry import (
    DEFAULT_OUTPAINT_GEOMETRY,
    GEOMETRY_AUTHORITY_PATH,
    RELATIVE_POSITION_MODE_ANCHOR_TOP_LEFT,
)
from examples.wanvideo_outpaint.inference.infer_support import (
    DistributedState,
    RoundTileInferenceHelper,
    TileStaticState,
    WindowRect,
    build_full_canvas_condition_builder,
    gather_ordered_tile_latents,
    window_from_dict,
)


@dataclass(frozen=True)
class SharedLayoutSource:
    """Round-shared anchor layout memory reused by all target tiles in a round."""

    layout_tokens_pre_rre: torch.Tensor
    layout_spatial_fine_tokens: Optional[torch.Tensor] = None
    layout_spatial_coarse_tokens: Optional[torch.Tensor] = None
    layout_spatial_grid_hw: Optional[Tuple[int, int]] = None

    @classmethod
    def from_layout_encoder_output(cls, layout_once: Dict[str, Any]) -> "SharedLayoutSource":
        return cls(
            layout_tokens_pre_rre=layout_once["layout_tokens_pre_rre"],
            layout_spatial_fine_tokens=layout_once.get("layout_spatial_fine_tokens"),
            layout_spatial_coarse_tokens=layout_once.get("layout_spatial_coarse_tokens"),
            layout_spatial_grid_hw=layout_once.get("layout_spatial_grid_hw"),
        )

    def repeat_for_batch(self, batch_size: int) -> Dict[str, Any]:
        return {
            "layout_tokens_pre_rre": self.layout_tokens_pre_rre.repeat(batch_size, 1, 1),
            "layout_spatial_fine_tokens": None
            if self.layout_spatial_fine_tokens is None
            else self.layout_spatial_fine_tokens.repeat(batch_size, 1, 1),
            "layout_spatial_coarse_tokens": None
            if self.layout_spatial_coarse_tokens is None
            else self.layout_spatial_coarse_tokens.repeat(batch_size, 1, 1),
            "layout_spatial_grid_hw": self.layout_spatial_grid_hw,
        }


def build_round_static_state(
    pipe: WanVideoOutpaintPipeline,
    helper: RoundTileInferenceHelper,
    canvas_video: torch.Tensor,
    known_mask_video: torch.Tensor,
    anchor_rect: WindowRect,
    tile_windows: Sequence[WindowRect],
    *,
    skip_empty_tiles: bool,
) -> Tuple[SharedLayoutSource, List[TileStaticState]]:
    if pipe.relative_position_mode != RELATIVE_POSITION_MODE_ANCHOR_TOP_LEFT:
        raise ValueError(
            "Inference round helper only supports the canonical DiT relative-position contract: "
            f"{RELATIVE_POSITION_MODE_ANCHOR_TOP_LEFT!r}. Got {pipe.relative_position_mode!r}."
        )

    # round anchor는 full canvas crop을 1회만 layout encode 한다.
    anchor_video = canvas_video[:, :, anchor_rect.top:anchor_rect.bottom, anchor_rect.left:anchor_rect.right]
    layout_once = pipe.layout_encoder(anchor_video=anchor_video.unsqueeze(0), return_dict=True)
    shared_layout_source = SharedLayoutSource.from_layout_encoder_output(layout_once)

    tile_states: List[TileStaticState] = []
    for tile in tile_windows:
        tile_video = canvas_video[:, :, tile.top:tile.bottom, tile.left:tile.right]
        tile_mask = known_mask_video[:, :, tile.top:tile.bottom, tile.left:tile.right]
        known_area = float(tile_mask.sum().item())
        if skip_empty_tiles and known_area <= 0.0:
            continue

        condition_video = tile_video * tile_mask
        latent_payload = pipe.condition_builder.build(
            target_video=tile_video.unsqueeze(0),
            condition_video=condition_video.unsqueeze(0),
            condition_mask_video=tile_mask.unsqueeze(0),
        )

        relative_position = torch.tensor(
            [[
                float(anchor_rect.top - tile.top),
                float(anchor_rect.left - tile.left),
                float(anchor_rect.height),
                float(anchor_rect.width),
                float(tile.height),
                float(tile.width),
            ]],
            device=pipe.device,
            dtype=pipe.torch_dtype,
        )
        relative_position_emb = pipe.rre_encoder(relative_position)
        overlap = anchor_rect.intersect(tile)
        sample_meta = {
            "geometry_authority": GEOMETRY_AUTHORITY_PATH,
            "relative_position_mode": pipe.relative_position_mode,
            "internal_canvas_size_hw": [int(canvas_video.shape[-2]), int(canvas_video.shape[-1])],
            "export_size_hw": list(DEFAULT_OUTPAINT_GEOMETRY.export_size_hw),
            "export_crop_rule": DEFAULT_OUTPAINT_GEOMETRY.export_crop.to_dict(),
            "target_window_working": tile.to_dict(),
            "anchor_window_working": anchor_rect.to_dict(),
            "overlap_window_working": None if overlap is None else overlap.to_dict(),
            "known_area_pixels": known_area,
        }
        tile_states.append(
            TileStaticState(
                window=tile,
                condition_latents=latent_payload["condition_latents"].to(device=pipe.device, dtype=pipe.torch_dtype),
                condition_mask_latents=latent_payload["condition_mask_latents"].to(device=pipe.device, dtype=pipe.torch_dtype),
                unknown_mask_latents=latent_payload["unknown_mask_latents"].to(device=pipe.device, dtype=pipe.torch_dtype),
                condition_mask_tokens=latent_payload["condition_mask_tokens"].to(device=pipe.device, dtype=pipe.torch_dtype),
                condition_token_roles=latent_payload["condition_token_roles"].to(device=pipe.device, dtype=pipe.torch_dtype),
                relative_position=relative_position,
                relative_position_emb=relative_position_emb,
                sample_meta=sample_meta,
            )
        )
    return shared_layout_source, tile_states


def run_round(
    pipe: WanVideoOutpaintPipeline,
    helper: RoundTileInferenceHelper,
    source_video: Sequence[Image.Image] | torch.Tensor,
    *,
    dist_state: DistributedState,
    canvas_height: int,
    canvas_width: int,
    prompt_context: torch.Tensor,
    negative_context: Optional[torch.Tensor],
    cfg_scale: float,
    seed: int,
    overlap: int,
    tile_batch_size: int,
    num_inference_steps: int,
    sigma_shift: float,
    skip_empty_tiles: bool,
    use_gradient_checkpointing: bool,
    use_gradient_checkpointing_offload: bool,
    vae_tiled: bool,
    vae_tile_size: Tuple[int, int],
    vae_tile_stride: Tuple[int, int],
) -> Tuple[List[Image.Image], Dict[str, Any]]:
    fit = helper.fit_video_inside_canvas(source_video, canvas_height=canvas_height, canvas_width=canvas_width)
    canvas_video = fit["canvas_video"]
    known_mask_video = fit["known_mask_video"]
    anchor_rect = window_from_dict(fit["meta"]["placed_window"])
    tile_windows = helper.generate_tile_windows(canvas_height=canvas_height, canvas_width=canvas_width, overlap=overlap)

    shared_layout_source, tile_states = build_round_static_state(
        pipe,
        helper,
        canvas_video,
        known_mask_video,
        anchor_rect,
        tile_windows,
        skip_empty_tiles=skip_empty_tiles,
    )
    if not tile_states:
        raise RuntimeError("No tile with known overlap survived. Adjust overlap/canvas settings.")

    full_canvas_builder = build_full_canvas_condition_builder(
        pipe,
        canvas_height,
        canvas_width,
        tiled=vae_tiled,
        tile_size=vae_tile_size,
        tile_stride=vae_tile_stride,
    )
    full_known_payload = full_canvas_builder.build(
        target_video=canvas_video.unsqueeze(0),
        condition_video=(canvas_video * known_mask_video).unsqueeze(0),
        condition_mask_video=known_mask_video.unsqueeze(0),
    )

    pipe.scheduler.set_timesteps(num_inference_steps=num_inference_steps, denoising_strength=1.0, shift=sigma_shift)
    canvas_latents = pipe.generate_noise(
        full_known_payload["input_latents"].shape,
        seed=seed,
        rand_device="cpu",
        device=pipe.device,
        torch_dtype=pipe.torch_dtype,
    )

    with torch.no_grad():
        timestep_progress = tqdm(
            pipe.scheduler.timesteps,
            desc=f"round {canvas_height}x{canvas_width}",
            dynamic_ncols=True,
            disable=not dist_state.is_main_process,
        )
        local_tile_entries = list(enumerate(tile_states))[dist_state.rank::dist_state.world_size]
        timestep_progress.set_postfix(
            tiles=f"{len(tile_states)}/{len(tile_windows)}",
            local_tiles=len(local_tile_entries),
            batch=tile_batch_size,
        )
        for timestep in timestep_progress:
            timestep_batch = timestep.unsqueeze(0).to(dtype=pipe.torch_dtype, device=pipe.device)
            local_latent_batches: List[torch.Tensor] = []
            local_prediction_indices: List[int] = []

            for group_start in range(0, len(local_tile_entries), tile_batch_size):
                indexed_group = local_tile_entries[group_start: group_start + tile_batch_size]
                group_indices = [global_index for global_index, _ in indexed_group]
                group = [state for _, state in indexed_group]
                latent_slices: List[torch.Tensor] = []
                cond_latents: List[torch.Tensor] = []
                cond_masks: List[torch.Tensor] = []
                unknown_masks: List[torch.Tensor] = []
                cond_token_masks: List[torch.Tensor] = []
                cond_token_roles: List[torch.Tensor] = []
                rel_positions: List[torch.Tensor] = []
                rel_embeddings: List[torch.Tensor] = []
                meta_batch: List[Dict[str, Any]] = []

                for state in group:
                    latent_rect = helper.pixel_rect_to_latent_rect(state.window)
                    latent_tile = canvas_latents[:, :, :, latent_rect.top:latent_rect.bottom, latent_rect.left:latent_rect.right]
                    latent_slices.append(latent_tile)
                    cond_latents.append(state.condition_latents)
                    cond_masks.append(state.condition_mask_latents)
                    unknown_masks.append(state.unknown_mask_latents)
                    cond_token_masks.append(state.condition_mask_tokens)
                    cond_token_roles.append(state.condition_token_roles)
                    rel_positions.append(state.relative_position)
                    rel_embeddings.append(state.relative_position_emb)
                    meta_batch.append(state.sample_meta)

                current_latents = torch.cat(latent_slices, dim=0)
                batch_condition_latents = torch.cat(cond_latents, dim=0)
                batch_condition_mask_latents = torch.cat(cond_masks, dim=0)
                batch_unknown_mask_latents = torch.cat(unknown_masks, dim=0)
                batch_condition_mask_tokens = torch.cat(cond_token_masks, dim=0)
                batch_condition_token_roles = torch.cat(cond_token_roles, dim=0)
                batch_relative_position = torch.cat(rel_positions, dim=0)
                batch_relative_position_emb = torch.cat(rel_embeddings, dim=0)
                batch_layout_source = shared_layout_source.repeat_for_batch(len(group))

                model_latents = batch_condition_mask_latents * batch_condition_latents + batch_unknown_mask_latents * current_latents
                token_timestep_map = pipe.condition_builder.build_token_timestep_map(batch_condition_mask_tokens, timestep_batch)
                layout_dit_input = pipe.build_layout_conditioning_payload(
                    layout_tokens_pre_rre=batch_layout_source["layout_tokens_pre_rre"],
                    relative_position=batch_relative_position,
                    relative_position_emb=batch_relative_position_emb,
                    layout_spatial_fine_tokens=batch_layout_source["layout_spatial_fine_tokens"],
                    layout_spatial_coarse_tokens=batch_layout_source["layout_spatial_coarse_tokens"],
                    layout_spatial_grid_hw=batch_layout_source["layout_spatial_grid_hw"],
                    condition_mask_tokens=batch_condition_mask_tokens,
                    condition_token_roles=batch_condition_token_roles,
                    sample_meta=meta_batch,
                )
                context_batch = prompt_context.repeat(len(group), 1, 1)
                noise_pred_pos = pipe.predict_noise(
                    latents=model_latents,
                    context=context_batch,
                    timestep=timestep_batch,
                    layout_dit_input=layout_dit_input,
                    condition_mask_tokens=batch_condition_mask_tokens,
                    token_timestep_map=token_timestep_map,
                    use_gradient_checkpointing=use_gradient_checkpointing,
                    use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
                )
                if negative_context is not None and cfg_scale != 1.0:
                    context_neg = negative_context.repeat(len(group), 1, 1)
                    noise_pred_neg = pipe.predict_noise(
                        latents=model_latents,
                        context=context_neg,
                        timestep=timestep_batch,
                        layout_dit_input=layout_dit_input,
                        condition_mask_tokens=batch_condition_mask_tokens,
                        token_timestep_map=token_timestep_map,
                        use_gradient_checkpointing=use_gradient_checkpointing,
                        use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
                    )
                    noise_pred = noise_pred_neg + cfg_scale * (noise_pred_pos - noise_pred_neg)
                else:
                    noise_pred = noise_pred_pos

                local_latent_batches.append(pipe.scheduler.step(noise_pred, timestep, current_latents))
                local_prediction_indices.extend(group_indices)

            if local_latent_batches:
                local_latents = torch.cat(local_latent_batches, dim=0)
            else:
                empty_shape = tuple(tile_states[0].condition_latents.shape[1:])
                local_latents = torch.zeros((0, *empty_shape), device=pipe.device, dtype=pipe.torch_dtype)
            local_indices_tensor = torch.tensor(local_prediction_indices, device=pipe.device, dtype=torch.long)
            ordered_tile_latents = gather_ordered_tile_latents(
                local_latents,
                local_indices_tensor,
                total_tiles=len(tile_states),
            )

            merge_windows = [state.window for state in tile_states]
            ordered_unknown_masks = [state.unknown_mask_latents for state in tile_states]
            ordered_tile_latents = helper.synchronize_overlap_latents(
                ordered_tile_latents,
                merge_windows,
                canvas_latent_shape=tuple(canvas_latents.shape),
                unknown_mask_latents=ordered_unknown_masks,
                seam_sync_strength=float(getattr(pipe, "seam_sync_strength", 0.0)),
            )
            canvas_latents = helper.merge_latent_tiles(
                ordered_tile_latents,
                merge_windows,
                canvas_latent_shape=tuple(canvas_latents.shape),
            )
            canvas_latents = helper.reclamp_known_region(
                canvas_latents,
                full_known_payload["condition_latents"].to(device=pipe.device, dtype=pipe.torch_dtype),
                full_known_payload["condition_mask_latents"].to(device=pipe.device, dtype=pipe.torch_dtype),
            )

        decoded = pipe.vae.decode(canvas_latents, device=pipe.device, tiled=vae_tiled, tile_size=vae_tile_size, tile_stride=vae_tile_stride)
        decoded_video = pipe.vae_output_to_video(decoded)

    round_meta = {
        "geometry_authority": GEOMETRY_AUTHORITY_PATH,
        "fit_meta": fit["meta"],
        "tile_count_total": len(tile_windows),
        "tile_count_used": len(tile_states),
        "anchor_window": anchor_rect.to_dict(),
        "layout_tokens_pre_rre_shape": list(shared_layout_source.layout_tokens_pre_rre.shape),
        "layout_spatial_fine_shape": None
        if shared_layout_source.layout_spatial_fine_tokens is None
        else list(shared_layout_source.layout_spatial_fine_tokens.shape),
        "layout_spatial_coarse_shape": None
        if shared_layout_source.layout_spatial_coarse_tokens is None
        else list(shared_layout_source.layout_spatial_coarse_tokens.shape),
        "layout_spatial_grid_hw": None
        if shared_layout_source.layout_spatial_grid_hw is None
        else list(shared_layout_source.layout_spatial_grid_hw),
        "layout_contract_version": int(pipe.layout_contract_version),
        "relative_position_mode": pipe.relative_position_mode,
        "tile_merge_policy": "gaussian_weighted_normalized_after_tile_step",
        "seam_sync_strength": float(getattr(pipe, "seam_sync_strength", 0.0)),
        "skip_empty_tiles": bool(skip_empty_tiles),
    }
    return decoded_video, round_meta
