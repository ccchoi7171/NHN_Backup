from __future__ import annotations

import argparse
import json
import os
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from HRVO.common import DEFAULT_FPS, DEFAULT_NUM_FRAMES, ensure_diffsynth_on_path, set_seed, downsample_mask_video, write_json
from HRVO.data.sample_builder import HRVOVideoDataset, collate_variable_batch
from HRVO.models.wan_outpaint_model import HRVOCAAConfig, HRVOWanOutpaintModel, collect_frozen_vs_trainable

ensure_diffsynth_on_path()
from diffsynth import ModelConfig  # type: ignore  # noqa: E402
from diffsynth.pipelines.wan_video import WanVideoPipeline  # type: ignore  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="HRVO adapter-only CAA training")
    p.add_argument("--train_csv", required=True)
    p.add_argument("--val_csv", default="")
    p.add_argument("--dataset_base_path", default="")
    p.add_argument("--pretrained_wan_path", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--max_steps", type=int, default=1000)
    p.add_argument("--save_interval", type=int, default=100)
    p.add_argument("--resume_from_checkpoint", default="")
    p.add_argument("--use_wandb", action="store_true")
    p.add_argument("--wandb_project", default="HRVO")
    p.add_argument("--wandb_run_name", default="")
    p.add_argument("--canvas_layers", default="8,12,16,20")
    p.add_argument("--lf_mode", default="gaussian_sigma40")
    p.add_argument("--prompt_dropout", type=float, default=0.8)
    p.add_argument("--num_frames", type=int, default=DEFAULT_NUM_FRAMES)
    p.add_argument("--target_fps", type=int, default=DEFAULT_FPS)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--attention_inner_dim", type=int, default=1024)
    p.add_argument("--attention_num_heads", type=int, default=8)
    p.add_argument("--condition_temporal_tokens", type=int, default=4)
    p.add_argument("--condition_spatial_tokens", type=int, default=8)
    p.add_argument("--gamma_anchor", type=float, default=1.0)
    p.add_argument("--gamma_lf", type=float, default=0.3)
    p.add_argument("--use_gradient_checkpointing", action="store_true")
    p.add_argument("--use_gradient_checkpointing_offload", action="store_true")
    p.add_argument("--limit_train_samples", type=int, default=0)
    p.add_argument("--limit_val_samples", type=int, default=1)
    return p


def is_dist() -> bool:
    return dist.is_available() and dist.is_initialized()


def is_rank0() -> bool:
    return (not is_dist()) or dist.get_rank() == 0


def setup_distributed() -> tuple[str, int, int]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        return f"cuda:{local_rank}", rank, world_size
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return device, 0, 1


def cleanup_distributed() -> None:
    if is_dist():
        dist.barrier()
        dist.destroy_process_group()


def resolve_tokenizer_root(pretrained_wan_path: str) -> str:
    candidate = Path(pretrained_wan_path) / "google" / "umt5-xxl"
    if candidate.exists():
        return str(candidate)
    repo_root = Path(__file__).resolve().parent.parent
    fallback = repo_root / "models" / "Wan-AI" / "Wan2.1-T2V-1.3B" / "google" / "umt5-xxl"
    if fallback.exists():
        return str(fallback)
    raise FileNotFoundError(f"Tokenizer root not found under {candidate} or {fallback}")


def load_wan_pipe(pretrained_wan_path: str, device: str, dtype: torch.dtype) -> WanVideoPipeline:
    tokenizer_root = resolve_tokenizer_root(pretrained_wan_path)
    model_configs = [
        ModelConfig(path=str(Path(pretrained_wan_path) / "diffusion_pytorch_model.safetensors")),
        ModelConfig(path=str(Path(pretrained_wan_path) / "models_t5_umt5-xxl-enc-bf16.pth")),
        ModelConfig(path=str(Path(pretrained_wan_path) / "Wan2.1_VAE.pth")),
    ]
    tokenizer_config = ModelConfig(path=tokenizer_root)
    return WanVideoPipeline.from_pretrained(
        torch_dtype=dtype,
        device=device,
        model_configs=model_configs,
        tokenizer_config=tokenizer_config,
        redirect_common_files=False,
    )


def encode_prompts(pipe: WanVideoPipeline, prompts: list[str], device: str, dtype: torch.dtype, prompt_dropout: float) -> torch.Tensor:
    outputs = []
    for prompt in prompts:
        use_prompt = prompt if torch.rand(1).item() > prompt_dropout else ""
        ids, mask = pipe.tokenizer(use_prompt, return_mask=True, add_special_tokens=True)
        ids = ids.to(device)
        mask = mask.to(device)
        seq_lens = mask.gt(0).sum(dim=1).long()
        prompt_emb = pipe.text_encoder(ids, mask).to(dtype=dtype, device=device)
        for i, v in enumerate(seq_lens):
            prompt_emb[i, v:] = 0
        outputs.append(prompt_emb)
    return torch.cat(outputs, dim=0)


def make_model_config(args: argparse.Namespace) -> HRVOCAAConfig:
    canvas_layers = tuple(int(x) for x in args.canvas_layers.split(",") if x.strip())
    return HRVOCAAConfig(
        canvas_layers=canvas_layers,
        condition_temporal_tokens=args.condition_temporal_tokens,
        condition_spatial_tokens=args.condition_spatial_tokens,
        attention_inner_dim=args.attention_inner_dim,
        attention_num_heads=args.attention_num_heads,
        gamma_anchor=args.gamma_anchor,
        gamma_lf=args.gamma_lf,
        use_norm_ca=True,
    )


def unwrap_model(model: torch.nn.Module) -> HRVOWanOutpaintModel:
    return model.module if isinstance(model, DDP) else model


def save_checkpoint(model: torch.nn.Module, optimizer: torch.optim.Optimizer, args: argparse.Namespace, step: int, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    model_unwrapped = unwrap_model(model)
    ckpt = {
        "global_step": step,
        "args": vars(args),
        "model_config": asdict(model_unwrapped.config),
        "model_state": model_unwrapped.get_trainable_state_dict(),
        "optimizer": optimizer.state_dict(),
    }
    path = output_dir / f"checkpoint-global-step-{step}.pt"
    torch.save(ckpt, path)
    return path


def resume_if_needed(model: torch.nn.Module, optimizer: torch.optim.Optimizer, checkpoint_path: str) -> int:
    if not checkpoint_path:
        return 0
    payload = torch.load(checkpoint_path, map_location="cpu")
    unwrap_model(model).load_trainable_state_dict(payload["model_state"])
    optimizer.load_state_dict(payload["optimizer"])
    return int(payload.get("global_step", 0))


def limit_dataset(dataset: HRVOVideoDataset, limit: int) -> HRVOVideoDataset:
    if limit > 0:
        dataset.rows = dataset.rows[:limit]
    return dataset


def save_preview_bundle(batch: dict[str, Any], output_dir: Path, prefix: str, fps: int) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_video_tensor(batch["target_video"][0].cpu(), output_dir / f"{prefix}_target.mp4", fps=fps)
    write_video_tensor(batch["global_lf_crop_video"][0].cpu(), output_dir / f"{prefix}_lf.mp4", fps=fps)
    write_video_tensor(batch["anchor_video"][0].cpu(), output_dir / f"{prefix}_anchor.mp4", fps=fps)
    write_json(batch["meta"][0], output_dir / f"{prefix}_meta.json")


def main() -> None:
    args = build_parser().parse_args()
    device, rank, world_size = setup_distributed()
    set_seed(args.seed)
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32

    output_dir = Path(args.output_dir)
    if is_rank0():
        output_dir.mkdir(parents=True, exist_ok=True)
        write_json(vars(args), output_dir / "train_config.json")

    pipe = load_wan_pipe(args.pretrained_wan_path, device=device, dtype=dtype)
    model_config = make_model_config(args)
    model = HRVOWanOutpaintModel(base_model=pipe.dit, config=model_config).to(device)
    frozen, trainable = collect_frozen_vs_trainable(model)
    if is_rank0():
        write_json({"frozen": frozen, "trainable": trainable}, output_dir / "parameter_scope.json")

    train_dataset = limit_dataset(HRVOVideoDataset(args.train_csv, dataset_base_path=args.dataset_base_path or None, num_frames=args.num_frames, lf_mode=args.lf_mode), args.limit_train_samples)
    val_dataset = None
    if args.val_csv:
        val_dataset = limit_dataset(HRVOVideoDataset(args.val_csv, dataset_base_path=args.dataset_base_path or None, num_frames=args.num_frames, lf_mode=args.lf_mode), args.limit_val_samples)

    train_sampler = DistributedSampler(train_dataset, shuffle=True) if world_size > 1 else None
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=train_sampler,
        shuffle=train_sampler is None,
        num_workers=args.num_workers,
        pin_memory=device.startswith("cuda"),
        collate_fn=collate_variable_batch,
        drop_last=False,
    )

    if world_size > 1:
        model = DDP(
            model,
            device_ids=[int(device.split(":")[-1])],
            broadcast_buffers=False,
            find_unused_parameters=False,
            init_sync=False,
            static_graph=True,
        )

    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr)
    global_step = resume_if_needed(model, optimizer, args.resume_from_checkpoint)
    pipe.scheduler.set_timesteps(num_inference_steps=pipe.scheduler.num_train_timesteps, training=True)
    set_seed(args.seed + rank)

    train_iter = iter(train_loader)
    log_path = output_dir / "train_log.jsonl"
    preview_dir = output_dir / "validation_preview"

    try:
        while global_step < args.max_steps:
            if train_sampler is not None and global_step % max(len(train_loader), 1) == 0:
                train_sampler.set_epoch(global_step)
            try:
                batch = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                batch = next(train_iter)

            target_video = batch["target_video"].to(device=device, dtype=dtype)
            lf_video = batch["global_lf_crop_video"].to(device=device, dtype=dtype)
            known_mask_video = batch["known_mask_video"].to(device=device, dtype=torch.float32)
            unknown_mask_video = batch["unknown_mask_video"].to(device=device, dtype=torch.float32)
            anchor_video = [video.to(device=device, dtype=dtype) for video in batch["anchor_video"]]
            context = encode_prompts(pipe, batch["caption"], device=device, dtype=dtype, prompt_dropout=args.prompt_dropout)

            with torch.no_grad():
                target_latent = pipe.vae.encode(target_video, device=device).to(device=device, dtype=dtype)
                lf_latent = pipe.vae.encode(lf_video, device=device).to(device=device, dtype=dtype)
                anchor_latent = [pipe.vae.encode([video], device=device)[0].to(device=device, dtype=dtype) for video in anchor_video]

            binary_mask_latent = torch.cat([
                downsample_mask_video(mask, target_latent.shape[2:]).to(device=device, dtype=dtype)
                for mask in known_mask_video
            ], dim=0)
            unknown_mask_latent = torch.cat([
                downsample_mask_video(mask, target_latent.shape[2:]).to(device=device, dtype=dtype)
                for mask in unknown_mask_video
            ], dim=0)
            masked_target_latent = target_latent * binary_mask_latent
            timestep_id = torch.randint(0, len(pipe.scheduler.timesteps), (1,))
            timestep = pipe.scheduler.timesteps[timestep_id].to(device=device, dtype=dtype)
            noise = torch.randn_like(target_latent)
            noisy_target_latent = pipe.scheduler.add_noise(target_latent, noise, timestep)

            optimizer.zero_grad(set_to_none=True)
            autocast_ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if device.startswith("cuda") else nullcontext()
            with autocast_ctx:
                noise_pred = model(
                    noisy_target_latent=noisy_target_latent,
                    masked_target_latent=masked_target_latent,
                    binary_mask_latent=binary_mask_latent,
                    anchor_latent=anchor_latent,
                    global_lf_latent=lf_latent,
                    context=context,
                    timestep=timestep.repeat(target_latent.shape[0]),
                    target_pos=batch["target_pos"].to(device=device, dtype=dtype),
                    anchor_pos=batch["anchor_pos"].to(device=device, dtype=dtype),
                    global_lf_pos=batch["global_lf_pos"].to(device=device, dtype=dtype),
                    anchor_relative_position=batch["anchor_relative_position"].to(device=device, dtype=dtype),
                    lf_relative_position=batch["lf_relative_position"].to(device=device, dtype=dtype),
                    use_gradient_checkpointing=args.use_gradient_checkpointing,
                    use_gradient_checkpointing_offload=args.use_gradient_checkpointing_offload,
                )
                training_target = pipe.scheduler.training_target(target_latent, noise, timestep)
                masked_sq_error = (noise_pred.float() - training_target.float()).pow(2) * unknown_mask_latent.float()
                denom = (unknown_mask_latent.float().sum() * noise_pred.shape[1]).clamp_min(1.0)
                loss = masked_sq_error.sum() / denom
                weight = pipe.scheduler.training_weight(timestep).to(device=device, dtype=loss.dtype)
                loss = loss * weight

            loss.backward()
            optimizer.step()
            global_step += 1

            if is_rank0():
                canvas_block = unwrap_model(model).base_model.blocks[unwrap_model(model).canvas_layers[0]]
                record = {
                    "step": global_step,
                    "loss": float(loss.detach().cpu().item()),
                    "timestep": float(timestep.detach().cpu().item()),
                    "gamma_anchor": float(canvas_block.visual_condition.gates.gamma_anchor.detach().cpu().item()),
                    "gamma_lf": float(canvas_block.visual_condition.gates.gamma_lf.detach().cpu().item()),
                }
                with log_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(record) + "\n")

            if global_step == 1 and is_rank0():
                save_preview_bundle(batch, preview_dir, prefix="step0001_inputs", fps=args.target_fps)
                preview_latent = pipe.scheduler.step(noise_pred[:1].detach(), timestep.detach().cpu(), noisy_target_latent[:1].detach(), to_final=True)
                preview_latent = binary_mask_latent[:1] * masked_target_latent[:1] + (1.0 - binary_mask_latent[:1]) * preview_latent
                with torch.no_grad():
                    preview_video = pipe.vae.decode(preview_latent, device=device)[0].cpu()
                write_video_tensor(preview_video, preview_dir / "step0001_prediction.mp4", fps=args.target_fps)

            if global_step % args.save_interval == 0 and is_rank0():
                save_checkpoint(model, optimizer, args, global_step, output_dir)

        if is_rank0():
            save_checkpoint(model, optimizer, args, global_step, output_dir)
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
