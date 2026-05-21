from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from HRVO.common import (
    Rect,
    centered_source_rect,
    crop_video,
    downsample_mask_video,
    export_canvas,
    write_json,
    write_video_tensor,
)
from HRVO.inference.round_manager import RoundManager
from HRVO.inference.tile_planner import GridTilePlanner, TilePlan


def encode_prompt(pipe, prompt: str, device: str, dtype: torch.dtype) -> torch.Tensor:
    ids, mask = pipe.tokenizer(prompt, return_mask=True, add_special_tokens=True)
    ids = ids.to(device)
    mask = mask.to(device)
    seq_lens = mask.gt(0).sum(dim=1).long()
    prompt_emb = pipe.text_encoder(ids, mask).to(dtype=dtype, device=device)
    for i, v in enumerate(seq_lens):
        prompt_emb[i, v:] = 0
    return prompt_emb


def _repeat_for_cfg(tensor: torch.Tensor) -> torch.Tensor:
    return torch.cat([tensor, tensor], dim=0)


def _encode_video_latent(vae, video: torch.Tensor, device: str, dtype: torch.dtype) -> torch.Tensor:
    latents = vae.encode(video.unsqueeze(0), device=device).to(device=device, dtype=dtype)
    return latents


def _encode_variable_video_latent(vae, video: torch.Tensor, device: str, dtype: torch.dtype) -> torch.Tensor:
    latents = vae.encode([video], device=device)[0].unsqueeze(0).to(device=device, dtype=dtype)
    return latents


def infer_single_tile(
    model,
    pipe,
    current_canvas: torch.Tensor,
    current_known_mask: torch.Tensor,
    lf_canvas: torch.Tensor,
    prompt_context: torch.Tensor,
    negative_context: torch.Tensor,
    target_rect: Rect,
    device: str,
    dtype: torch.dtype,
    num_inference_steps: int,
    guidance_scale: float,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    known_tile = crop_video(current_canvas, target_rect)
    known_mask_tile = crop_video(current_known_mask, target_rect)
    lf_crop = crop_video(lf_canvas, target_rect)
    anchor_rect = target_rect
    anchor_video = known_tile * known_mask_tile

    with torch.no_grad():
        known_latent = _encode_video_latent(pipe.vae, known_tile, device=device, dtype=dtype)
        anchor_latent = _encode_variable_video_latent(pipe.vae, anchor_video, device=device, dtype=dtype)
        lf_latent = _encode_video_latent(pipe.vae, lf_crop, device=device, dtype=dtype)

    binary_mask_latent = downsample_mask_video(known_mask_tile, known_latent.shape[2:]).to(device=device, dtype=dtype)
    latent_noise = torch.randn(
        known_latent.shape,
        generator=generator,
        device=device,
        dtype=dtype,
    )
    latents = binary_mask_latent * known_latent + (1.0 - binary_mask_latent) * latent_noise

    pipe.scheduler.set_timesteps(num_inference_steps)
    target_pos = torch.tensor([[target_rect.top, target_rect.left, target_rect.height, target_rect.width]], device=device, dtype=dtype)
    anchor_pos = torch.tensor([[anchor_rect.top, anchor_rect.left, anchor_rect.height, anchor_rect.width]], device=device, dtype=dtype)
    lf_pos = target_pos.clone()
    anchor_rel = torch.tensor([[
        (anchor_rect.top - target_rect.top) / 1088.0,
        (anchor_rect.left - target_rect.left) / 1920.0,
        anchor_rect.height / 1088.0,
        anchor_rect.width / 1920.0,
        target_rect.height / 1088.0,
        target_rect.width / 1920.0,
    ]], device=device, dtype=dtype)
    lf_rel = torch.tensor([[
        0.0,
        0.0,
        target_rect.height / 1088.0,
        target_rect.width / 1920.0,
        target_rect.height / 1088.0,
        target_rect.width / 1920.0,
    ]], device=device, dtype=dtype)

    with torch.no_grad():
        for timestep in pipe.scheduler.timesteps:
            t = timestep.to(device=device, dtype=dtype).reshape(1)
            if guidance_scale != 1.0:
                model_pred = model(
                    noisy_target_latent=_repeat_for_cfg(latents),
                    masked_target_latent=_repeat_for_cfg(known_latent),
                    binary_mask_latent=_repeat_for_cfg(binary_mask_latent),
                    anchor_latent=_repeat_for_cfg(anchor_latent),
                    global_lf_latent=_repeat_for_cfg(lf_latent),
                    context=torch.cat([negative_context, prompt_context], dim=0),
                    timestep=t.repeat(2),
                    target_pos=_repeat_for_cfg(target_pos),
                    anchor_pos=_repeat_for_cfg(anchor_pos),
                    global_lf_pos=_repeat_for_cfg(lf_pos),
                    anchor_relative_position=_repeat_for_cfg(anchor_rel),
                    lf_relative_position=_repeat_for_cfg(lf_rel),
                )
                noise_uncond, noise_cond = model_pred.chunk(2, dim=0)
                noise_pred = noise_uncond + guidance_scale * (noise_cond - noise_uncond)
            else:
                noise_pred = model(
                    noisy_target_latent=latents,
                    masked_target_latent=known_latent,
                    binary_mask_latent=binary_mask_latent,
                    anchor_latent=anchor_latent,
                    global_lf_latent=lf_latent,
                    context=prompt_context,
                    timestep=t,
                    target_pos=target_pos,
                    anchor_pos=anchor_pos,
                    global_lf_pos=lf_pos,
                    anchor_relative_position=anchor_rel,
                    lf_relative_position=lf_rel,
                )
            latents = pipe.scheduler.step(noise_pred, timestep, latents)
            latents = binary_mask_latent * known_latent + (1.0 - binary_mask_latent) * latents

        decoded = pipe.vae.decode(latents, device=device)[0].to(dtype=current_canvas.dtype)
    unknown_mask_tile = 1.0 - known_mask_tile
    meta = {
        "target_rect": target_rect.to_dict(),
        "anchor_rect": anchor_rect.to_dict(),
        "known_fraction": float(known_mask_tile.mean().item()),
    }
    return decoded, unknown_mask_tile, meta


def run_tiled_generation(
    model,
    pipe,
    source_video: torch.Tensor,
    lf_canvas: torch.Tensor,
    prompt: str,
    output_dir: str,
    tile_size: int,
    num_inference_steps: int,
    guidance_scale: float,
    tile_overlap: int,
    temporal_chunk_size: int,
    num_rounds: int,
    final_width: int,
    final_height: int,
    seed: int,
    device: str,
    dtype: torch.dtype,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    planner = GridTilePlanner(tile_hw=(tile_size, tile_size), overlap=tile_overlap)
    prompt_context = encode_prompt(pipe, prompt, device=device, dtype=dtype)
    negative_context = encode_prompt(pipe, "", device=device, dtype=dtype)

    tile_metas: list[dict[str, Any]] = []
    final_chunks: list[torch.Tensor] = []
    total_frames = source_video.shape[1]
    chunk_size = min(max(int(temporal_chunk_size), 1), total_frames)
    for chunk_start in range(0, total_frames, chunk_size):
        chunk_end = min(chunk_start + chunk_size, total_frames)
        chunk_source = source_video[:, chunk_start:chunk_end]
        chunk_lf = lf_canvas[:, chunk_start:chunk_end]
        round_manager = RoundManager(source_video=chunk_source, source_rect=centered_source_rect())
        generator = torch.Generator(device=device)
        generator.manual_seed(seed + chunk_start)
        planned_tiles = planner.plan()
        effective_rounds = max(int(num_rounds), 1)
        base_tiles_per_round, extra_tiles = divmod(len(planned_tiles), effective_rounds)
        round_slices: list[list[TilePlan]] = []
        offset = 0
        for round_idx in range(effective_rounds):
            count = base_tiles_per_round + (1 if round_idx < extra_tiles else 0)
            if count <= 0:
                continue
            round_slices.append(planned_tiles[offset:offset + count])
            offset += count

        for round_index, round_tiles in enumerate(round_slices, start=1):
            for tile in round_tiles:
                current_canvas = round_manager.current_canvas().to(device=device, dtype=dtype)
                current_known_mask = round_manager.current_known_mask().to(device=device, dtype=dtype)
                tile_video, tile_unknown_mask, meta = infer_single_tile(
                    model=model,
                    pipe=pipe,
                    current_canvas=current_canvas,
                    current_known_mask=current_known_mask,
                    lf_canvas=chunk_lf.to(device=device, dtype=dtype),
                    prompt_context=prompt_context,
                    negative_context=negative_context,
                    target_rect=tile.rect,
                    device=device,
                    dtype=dtype,
                    num_inference_steps=num_inference_steps,
                    guidance_scale=guidance_scale,
                    generator=generator,
                )
                round_manager.apply_generated_tile(tile_video.cpu(), tile.rect, tile_unknown_mask.cpu())
                meta["order"] = tile.order
                meta["round_index"] = round_index
                meta["temporal_range"] = [chunk_start, chunk_end]
                tile_metas.append(meta)
        final_chunks.append(round_manager.current_canvas())

    final_canvas = torch.cat(final_chunks, dim=1)
    export_video = export_canvas(final_canvas, final_hw=(final_height, final_width))
    write_video_tensor(final_canvas, output_dir / "final_canvas_1920x1088.mp4")
    write_video_tensor(export_video, output_dir / f"final_export_{final_width}x{final_height}.mp4")
    write_json(
        {
            "tiles": tile_metas,
            "num_tiles": len(tile_metas),
            "steps": num_inference_steps,
            "temporal_chunk_size": chunk_size,
            "num_chunks": len(final_chunks),
            "num_rounds": max(int(num_rounds), 1),
            "final_export_hw": [final_height, final_width],
        },
        output_dir / "tile_meta.json",
    )
    return {
        "final_canvas": final_canvas,
        "final_export": export_video,
        "tile_meta": tile_metas,
        "output_dir": str(output_dir),
    }
