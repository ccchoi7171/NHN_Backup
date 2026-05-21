from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Optional

THIS_FILE = Path(__file__).resolve()
DIFFSYNTH_ROOT = THIS_FILE.parents[3]
if str(DIFFSYNTH_ROOT) not in sys.path:
    sys.path.insert(0, str(DIFFSYNTH_ROOT))

from examples.wanvideo_outpaint.common_runtime import (
    ensure_dir,
    ensure_imageio_stub,
    parse_torch_dtype,
    resolve_wan_model_configs,
    resolve_wan_tokenizer_config,
    TemporalSamplingError,
)
from diffsynth.pipelines.wan_video_outpaint_geometry import DEFAULT_OUTPAINT_GEOMETRY
from examples.wanvideo_outpaint.model_training.train_batch import (
    build_manual_training_batch,
    dump_first_sample_debug,
    read_csv_rows,
    sample_rows_with_replacement,
)
from examples.wanvideo_outpaint.model_training.train_support import (
    OutpaintTrainModule,
    ResumeState,
    collect_trainable_parameters,
    configure_trainable_modules,
    lazy_import_diffsynth,
    load_checkpoint_if_available,
    mean_loss_for_logging,
    save_checkpoint,
    unwrap_train_module,
)
from examples.wanvideo_outpaint.model_training.train_validation import (
    build_validation_plan,
    resolve_validation_metadata_path,
    run_validation,
)

ensure_imageio_stub()

try:
    import accelerate
except ModuleNotFoundError:
    accelerate = None  # type: ignore[assignment]

import torch
from tqdm import tqdm

try:
    import wandb
except ModuleNotFoundError:
    wandb = None  # type: ignore[assignment]

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ModelConfig = None
WanVideoOutpaintPipeline = None


def _lazy_import_diffsynth() -> None:
    global ModelConfig, WanVideoOutpaintPipeline
    ModelConfig, WanVideoOutpaintPipeline = lazy_import_diffsynth()


def _sanitize_wandb_config(args: argparse.Namespace) -> dict[str, object]:
    return {key: value for key, value in vars(args).items()}


def _optimizer_lr(optimizer: torch.optim.Optimizer) -> float:
    if not optimizer.param_groups:
        return 0.0
    return float(optimizer.param_groups[0].get("lr", 0.0))


def _gpu_reserved_mib(device: torch.device) -> float:
    if device.type != "cuda" or not torch.cuda.is_available():
        return 0.0
    return float(torch.cuda.memory_reserved(device) / (1024 ** 2))


def _layout_alpha_abs_mean(dit: Optional[torch.nn.Module]) -> float:
    if dit is None:
        return 0.0
    values = [
        parameter.detach().abs().mean()
        for name, parameter in dit.named_parameters()
        if name.endswith("layout_alpha")
    ]
    if not values:
        return 0.0
    stacked = torch.stack([value.to(dtype=torch.float32) for value in values])
    return float(stacked.mean().item())


def _count_module_grad_params(module: Optional[torch.nn.Module]) -> int:
    if module is None:
        return 0
    return sum(1 for parameter in module.parameters() if parameter.grad is not None)


def _count_dit_nonlayout_grad_params(dit: Optional[torch.nn.Module]) -> int:
    if dit is None:
        return 0
    return sum(
        1
        for name, parameter in dit.named_parameters()
        if parameter.grad is not None
        and ".layout_attn." not in name
        and not name.endswith("layout_alpha")
    )


def _maybe_init_wandb(
    args: argparse.Namespace,
    *,
    output_dir: Path,
    accelerator: accelerate.Accelerator,
    resume_state: ResumeState,
) -> Optional["wandb.sdk.wandb_run.Run"]:
    if not args.enable_wandb or not accelerator.is_main_process:
        return None
    if wandb is None:
        raise ModuleNotFoundError(
            "wandb is required when --enable_wandb is set. Install it in your training environment, e.g. `pip install wandb`."
        )
    api_key = os.environ.get("WANDB_API_KEY")
    if api_key:
        wandb.login(key=api_key, relogin=True)
    metadata_path = output_dir / "wandb_run.json"
    persisted_state: dict[str, Optional[str]] = {}
    if metadata_path.exists():
        try:
            persisted_state = json.loads(metadata_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            persisted_state = {}

    run_id = resume_state.wandb_run_id or persisted_state.get("run_id")
    project = args.wandb_project or resume_state.wandb_project or persisted_state.get("project")
    entity = args.wandb_entity or resume_state.wandb_entity or persisted_state.get("entity")
    run_name = args.wandb_run_name or resume_state.wandb_run_name or persisted_state.get("run_name")

    init_kwargs: dict[str, object] = {
        "project": project,
        "entity": entity,
        "name": run_name,
        "dir": str(output_dir),
        "config": _sanitize_wandb_config(args),
    }
    if resume_state.global_step > 0 and run_id:
        init_kwargs["id"] = run_id
        init_kwargs["resume"] = "must"

    run = wandb.init(**init_kwargs)
    metadata = {
        "run_id": run.id,
        "project": project,
        "entity": entity,
        "run_name": run.name,
    }
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    args._wandb_run_id = run.id
    args.wandb_project = project
    args.wandb_entity = entity
    args.wandb_run_name = run.name
    return run


def train(args: argparse.Namespace) -> None:
    if accelerate is None:
        raise ModuleNotFoundError(
            "accelerate is required for outpaint training. Install it in your training environment, e.g. `pip install accelerate`."
        )
    _lazy_import_diffsynth()
    accelerator = accelerate.Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        kwargs_handlers=[accelerate.DistributedDataParallelKwargs(find_unused_parameters=args.find_unused_parameters)],
    )

    device = accelerator.device if accelerator.num_processes > 1 else torch.device(args.device)
    torch_dtype = parse_torch_dtype(args.torch_dtype, str(device))
    process_seed = int(args.seed + accelerator.process_index)
    torch.manual_seed(process_seed)
    random.seed(process_seed)

    output_dir = Path(args.output_dir)
    if accelerator.is_main_process:
        ensure_dir(output_dir)
        if args.dump_first_sample_dir is not None:
            ensure_dir(Path(args.dump_first_sample_dir))
    accelerator.wait_for_everyone()

    train_metadata_path = Path(args.dataset_metadata_path)
    rows = read_csv_rows(train_metadata_path)
    validation_metadata_path = resolve_validation_metadata_path(train_metadata_path, args.validation_metadata_path)
    validation_rows = [] if validation_metadata_path is None else read_csv_rows(validation_metadata_path)
    sampling_rows = [dict(row) for row in rows]
    rng = random.Random(process_seed)
    validation_base_path = (
        Path(args.validation_base_path).resolve()
        if args.validation_base_path is not None
        else (Path(args.dataset_base_path).resolve() if args.dataset_base_path else None)
    )
    validation_metrics_path = output_dir / "validation_metrics.jsonl"
    if args.enable_layout_attn and not args.sam_checkpoint_path:
        raise ValueError(
            "SAM-backed layout conditioning requires --sam_checkpoint_path when --enable_layout_attn is active."
        )

    pipe = WanVideoOutpaintPipeline.from_pretrained(
        torch_dtype=torch_dtype,
        device=device,
        model_configs=resolve_wan_model_configs(
            ModelConfig,
            explicit_paths=args.model_path,
            diffsynth_root=DIFFSYNTH_ROOT,
            model_id=args.model_id,
        ),
        tokenizer_config=resolve_wan_tokenizer_config(
            ModelConfig,
            explicit_path=args.tokenizer_path,
            diffsynth_root=DIFFSYNTH_ROOT,
            model_id=args.model_id,
        ),
        enable_layout_attn=args.enable_layout_attn,
        seam_sync_strength=0.0 if args.seam_sync_strength is None else float(args.seam_sync_strength),
    )
    pipe.configure_layout_backbone(
        sam_checkpoint_path=args.sam_checkpoint_path,
        sam_model_type=args.sam_model_type,
    )
    pipe.configure_layout_attention_runtime(
        seam_sync_strength=0.0 if args.seam_sync_strength is None else float(args.seam_sync_strength),
    )
    # training path는 geometry authority의 canonical contract를 기본으로 하되,
    # 명시적 CLI override가 있으면 이 지점에서 pipeline/sample_builder/helper 전체에 함께 동기화한다.
    pipe.apply_runtime_geometry(
        target_height=int(args.height),
        target_width=int(args.width),
        num_frames=int(args.num_frames),
        working_height=int(args.sample_size[0]),
        working_width=int(args.sample_size[1]),
        dynamic_anchor_size=bool(DEFAULT_OUTPAINT_GEOMETRY.dynamic_anchor_size),
        anchor_size=tuple(int(value) for value in args.anchor_size),
        overlap_ratio=tuple(float(value) for value in args.overlap_ratio),
        relative_position_mode=DEFAULT_OUTPAINT_GEOMETRY.relative_position_mode,
    )
    pipe.condition_builder.tiled = bool(args.vae_tiled)
    pipe.condition_builder.tile_size = tuple(args.vae_tile_size)
    pipe.condition_builder.tile_stride = tuple(args.vae_tile_stride)

    if args.trainable_pattern:
        trainable_patterns = list(args.trainable_pattern)
    else:
        if args.enable_layout_attn:
            trainable_patterns = ["layout_attn", "layout_alpha", "layout_encoder", "rre_encoder"]
        else:
            trainable_patterns = ["dit"]

    trainable_params, total_params, matched_names = configure_trainable_modules(pipe, trainable_patterns)
    train_module = OutpaintTrainModule(pipe)
    parameters = collect_trainable_parameters(train_module)
    optimizer = torch.optim.AdamW(parameters, lr=args.learning_rate, weight_decay=args.weight_decay)
    validation_seed_base = int(args.seed + args.validation_seed_offset)
    fixed_validation_plan = (
        build_validation_plan(
            validation_rows,
            num_samples=args.validation_num_samples,
            base_seed=validation_seed_base,
            stochastic=False,
        )
        if validation_rows and args.validation_num_samples > 0
        else []
    )

    resume_state = load_checkpoint_if_available(
        Path(args.resume_checkpoint) if args.resume_checkpoint else None,
        train_module,
    )
    wandb_run = _maybe_init_wandb(
        args,
        output_dir=output_dir,
        accelerator=accelerator,
        resume_state=resume_state,
    )

    train_module, optimizer = accelerator.prepare(train_module, optimizer)
    if resume_state.optimizer_state is not None:
        optimizer.load_state_dict(resume_state.optimizer_state)

    base_train_module = unwrap_train_module(train_module, accelerator)
    base_pipe = base_train_module.sync_pipe_modules()
    effective_global_batch_size = int(args.batch_size * accelerator.num_processes * args.gradient_accumulation_steps)

    metrics_path = output_dir / "metrics.jsonl"
    global_step = int(resume_state.global_step)
    micro_step = int(resume_state.micro_step)
    accumulation_loss_sum = 0.0
    optimizer.zero_grad(set_to_none=True)

    if wandb_run is not None:
        wandb.log(
            {
                "train/effective_global_batch_size": effective_global_batch_size,
                "train/trainable_param_count": int(trainable_params),
                "audit/text_encoder_grad_param_count": _count_module_grad_params(base_pipe.text_encoder),
                "audit/vae_grad_param_count": _count_module_grad_params(base_pipe.vae),
                "audit/dit_nonlayout_grad_param_count": _count_dit_nonlayout_grad_params(base_pipe.dit),
                "ckpt/checkpoint_format": "full_dit" if args.save_full_dit else "adapter_only",
            },
            step=global_step,
        )

    progress_bar = tqdm(
        total=args.max_train_steps,
        initial=global_step,
        desc="outpaint-train",
        dynamic_ncols=True,
        disable=not accelerator.is_main_process,
    )
    last_val_loss: Optional[float] = None
    if accelerator.is_main_process and validation_metadata_path is not None and args.validation_every > 0:
        fixed_rows = [item.row_index for item in fixed_validation_plan]
        tqdm.write(
            f"[validation] enabled: path={validation_metadata_path} every={args.validation_every} "
            f"samples={args.validation_num_samples} batch={args.validation_batch_size} "
            f"mode={'stochastic' if args.stochastic_validation else 'fixed'} "
            f"fixed_rows={fixed_rows if not args.stochastic_validation else 'n/a'}"
        )

    while global_step < args.max_train_steps:
        step_wall_start = time.perf_counter()
        batch_retry_count = 0
        while True:
            batch_rows = sample_rows_with_replacement(sampling_rows, args.batch_size, rng)
            per_step_seed_base = (
                args.seed
                + micro_step * (args.batch_size * accelerator.num_processes)
                + accelerator.process_index * args.batch_size
                + batch_retry_count * 100003
            )
            try:
                batch = build_manual_training_batch(
                    base_pipe,
                    batch_rows,
                    dataset_base_path=Path(args.dataset_base_path).resolve() if args.dataset_base_path else None,
                    base_sample_seed=per_step_seed_base,
                    target_fps=float(args.target_fps),
                )
                break
            except TemporalSamplingError as exc:
                batch_retry_count += 1
                if batch_retry_count >= 32:
                    raise RuntimeError(
                        "Failed to build a valid contiguous 81-frame training batch after 32 resample attempts."
                    ) from exc
                if accelerator.is_main_process and batch_retry_count == 1:
                    tqdm.write(
                        "[temporal-resample] encountered an invalid source for contiguous 81-frame sampling; "
                        "resampling rows."
                    )
        if micro_step == 0 and args.dump_first_sample_dir is not None and accelerator.is_main_process:
            dump_first_sample_debug(batch, Path(args.dump_first_sample_dir))

        with accelerator.accumulate(train_module):
            loss = train_module(
                batch.batch,
                use_gradient_checkpointing=args.use_gradient_checkpointing,
                use_gradient_checkpointing_offload=args.use_gradient_checkpointing_offload,
            )
            reduced_loss = mean_loss_for_logging(loss, accelerator)
            accelerator.backward(loss)
            if args.max_grad_norm is not None and accelerator.sync_gradients:
                accelerator.clip_grad_norm_(train_module.parameters(), args.max_grad_norm)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        micro_step += 1
        accumulation_loss_sum += float(reduced_loss)

        if not accelerator.sync_gradients:
            continue

        global_step += 1
        mean_accumulated_loss = accumulation_loss_sum / float(args.gradient_accumulation_steps)
        accumulation_loss_sum = 0.0
        step_time_sec = float(time.perf_counter() - step_wall_start)
        samples_per_sec = 0.0 if step_time_sec <= 0 else effective_global_batch_size / step_time_sec

        if accelerator.is_main_process and (args.log_every <= 0 or global_step % args.log_every == 0):
            metrics = {
                "global_step": int(global_step),
                "micro_step": int(micro_step),
                "loss": float(mean_accumulated_loss),
                "trainable_params": int(trainable_params),
                "total_params": int(total_params),
                "world_size": int(accelerator.num_processes),
                "per_device_batch_size": int(args.batch_size),
                "effective_global_batch_size": effective_global_batch_size,
            }
            with metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(metrics, ensure_ascii=False) + "\n")
            if wandb_run is not None:
                wandb.log(
                    {
                        "train/loss": float(mean_accumulated_loss),
                        "train/lr": _optimizer_lr(optimizer),
                        "train/global_step": int(global_step),
                        "train/step_time_sec": step_time_sec,
                        "train/samples_per_sec": samples_per_sec,
                        "gpu/reserved_mib": _gpu_reserved_mib(accelerator.device),
                        "param/layout_alpha_abs_mean": _layout_alpha_abs_mean(base_pipe.dit),
                    },
                    step=global_step,
                )

        first_meta = batch.first_sample.get("sample_meta", {})
        if accelerator.is_main_process:
            progress_bar.set_postfix(
                gstep=global_step,
                mstep=micro_step,
                loss=f"{mean_accumulated_loss:.5f}",
                trainable=f"{trainable_params/1e6:.2f}M",
                gas=args.gradient_accumulation_steps,
                clip_start=first_meta.get("source_clip_start", "n/a"),
                world=accelerator.num_processes,
                val="n/a" if last_val_loss is None else f"{last_val_loss:.5f}",
            )
            progress_bar.update(1)

        if args.save_every > 0 and global_step % args.save_every == 0:
            # save_checkpoint() 내부가 wait_for_everyone + main-process guard를 소유하므로
            # multi-process에서는 모든 rank가 여기까지 들어와야 barrier hang이 나지 않는다.
            checkpoint_path = output_dir / f"checkpoint-global-step-{global_step}.pt"
            save_checkpoint(
                checkpoint_path,
                accelerator,
                train_module,
                optimizer,
                global_step,
                micro_step,
                args,
            )
            if wandb_run is not None:
                wandb.log(
                    {
                        "ckpt/last_checkpoint_step": int(global_step),
                        "ckpt/last_checkpoint_path": str(checkpoint_path),
                    },
                    step=global_step,
                )

        validation_plan = (
            build_validation_plan(
                validation_rows,
                num_samples=args.validation_num_samples,
                base_seed=validation_seed_base,
                stochastic=True,
                step_seed=validation_seed_base + global_step,
            )
            if args.stochastic_validation
            else fixed_validation_plan
        )
        should_run_validation = (
            validation_metadata_path is not None
            and len(validation_plan) > 0
            and args.validation_every > 0
            and global_step > resume_state.global_step
            and global_step % args.validation_every == 0
        )
        if should_run_validation:
            validation_summary = run_validation(
                train_module,
                validation_plan,
                dataset_base_path=validation_base_path,
                args=args,
                accelerator=accelerator,
                global_step=global_step,
            )
            last_val_loss = None if validation_summary is None else validation_summary.loss
            if accelerator.is_main_process and validation_summary is not None:
                val_metrics = {
                    "global_step": int(global_step),
                    "micro_step": int(micro_step),
                    "val_loss": float(validation_summary.loss),
                    "validation_num_samples": int(validation_summary.num_samples),
                    "validation_batch_size": int(args.validation_batch_size),
                    "validation_known_ratio_mean": float(validation_summary.known_ratio_mean),
                    "validation_mode": "stochastic" if args.stochastic_validation else "fixed",
                    "validation_rows": [int(item.row_index) for item in validation_plan],
                    "world_size": int(accelerator.num_processes),
                }
                with validation_metrics_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(val_metrics, ensure_ascii=False) + "\n")
                tqdm.write(
                    f"[validation] global_step={global_step} val_loss={validation_summary.loss:.5f} "
                    f"samples={args.validation_num_samples} mode={'stochastic' if args.stochastic_validation else 'fixed'}"
                )
                if wandb_run is not None:
                    wandb.log(
                        {
                            "val/loss": float(validation_summary.loss),
                            "val/num_samples": int(validation_summary.num_samples),
                            "val/known_ratio_mean": float(validation_summary.known_ratio_mean),
                        },
                        step=global_step,
                    )

    accelerator.wait_for_everyone()
    # final checkpoint도 save_checkpoint()가 내부 barrier를 가지므로 main process만 호출하면 hang 난다.
    # 모든 rank가 호출하고, 실제 파일 저장은 함수 내부 main-process guard에 맡긴다.
    final_checkpoint_path = output_dir / "checkpoint-final.pt"
    save_checkpoint(final_checkpoint_path, accelerator, train_module, optimizer, global_step, micro_step, args)
    if wandb_run is not None:
        wandb.log(
            {
                "ckpt/last_checkpoint_step": int(global_step),
                "ckpt/last_checkpoint_path": str(final_checkpoint_path),
            },
            step=global_step,
        )
    if accelerator.is_main_process:
        summary = {
            "max_train_steps": int(args.max_train_steps),
            "completed_global_steps": int(global_step),
            "completed_micro_steps": int(micro_step),
            "checkpoint_format": "full_dit" if args.save_full_dit else "adapter_only",
            "validation_mode": "stochastic" if args.stochastic_validation else "fixed",
            "fixed_validation_rows": [int(item.row_index) for item in fixed_validation_plan],
            "trainable_patterns": trainable_patterns,
            "matched_param_count": len(matched_names),
            "trainable_params": int(trainable_params),
            "total_params": int(total_params),
            "world_size": int(accelerator.num_processes),
            "per_device_batch_size": int(args.batch_size),
            "effective_global_batch_size": effective_global_batch_size,
            "target_fps": float(args.target_fps),
            "num_frames": int(args.num_frames),
            "sampling_pool_rows_per_process": int(len(sampling_rows)),
            "global_dataset_rows": int(len(rows)),
        }
        (output_dir / "train_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if wandb_run is not None:
        wandb_run.finish()
