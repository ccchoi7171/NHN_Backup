import os, torch
from tqdm import tqdm
from accelerate import Accelerator
from .training_module import DiffusionTrainingModule
from .logger import ModelLogger
from diffsynth.core import OffloadTrainingManager


def maybe_init_wandb(accelerator: Accelerator, args, output_path: str, train_dataset=None, val_dataset=None):
    if args is None or not getattr(args, "use_wandb", False) or not accelerator.is_main_process:
        return None
    try:
        import wandb
    except ImportError as e:
        raise RuntimeError("`--use_wandb` was requested but the `wandb` package is not installed in the active environment.") from e

    api_key = getattr(args, "wandb_api_key", None) or os.environ.get("WANDB_API_KEY")
    if api_key:
        wandb.login(key=api_key, relogin=True)

    run = wandb.init(
        project=getattr(args, "wandb_project", None),
        name=getattr(args, "wandb_run_name", None),
        entity=getattr(args, "wandb_entity", None),
        dir=output_path,
        config={
            **vars(args),
            "train_dataset_length": None if train_dataset is None else len(train_dataset),
            "val_dataset_length": None if val_dataset is None else len(val_dataset),
            "output_path": output_path,
        },
    )
    return run


def maybe_log_wandb(run, step: int, metrics: dict):
    if run is None:
        return
    cleaned_metrics = {}
    for key, value in metrics.items():
        if value is None:
            continue
        if isinstance(value, torch.Tensor):
            value = value.detach().float().item()
        cleaned_metrics[key] = value
    if cleaned_metrics:
        run.log(cleaned_metrics, step=step)


def maybe_load_training_state(accelerator: Accelerator, args):
    if args is None:
        return
    resume_state_path = getattr(args, "resume_state_path", None)
    if not resume_state_path:
        return
    accelerator.print(f"[resume] loading training state from {resume_state_path}")
    accelerator.load_state(resume_state_path)


def maybe_save_training_state(accelerator: Accelerator, args, model_logger: ModelLogger):
    if args is None or not getattr(args, "save_training_state", False):
        return
    state_dir = os.path.join(model_logger.output_path, f"step-{model_logger.num_steps}.state")
    accelerator.wait_for_everyone()
    accelerator.save_state(state_dir)


def resolve_resume_position(model_logger: ModelLogger, steps_per_epoch: int):
    if steps_per_epoch <= 0:
        return 0, 0
    completed_steps = max(0, int(model_logger.num_steps))
    start_epoch = completed_steps // steps_per_epoch
    skip_batches = completed_steps % steps_per_epoch
    return start_epoch, skip_batches


def resolve_collate_fn(dataset, batch_size: int):
    if hasattr(dataset, "collate_fn"):
        return dataset.collate_fn
    if batch_size != 1:
        raise ValueError(
            f"Dataset {dataset.__class__.__name__} does not provide collate_fn, "
            f"but batch_size_per_gpu={batch_size} was requested."
        )
    return lambda x: x[0]


def mark_optimizer_step_for_scheduler(optimizer, scheduler):
    candidates = [optimizer]
    scheduler_optimizer = getattr(scheduler, "optimizer", None)
    if scheduler_optimizer is not None and scheduler_optimizer is not optimizer:
        candidates.append(scheduler_optimizer)
    wrapped_scheduler = getattr(scheduler, "scheduler", None)
    wrapped_scheduler_optimizer = getattr(wrapped_scheduler, "optimizer", None)
    if wrapped_scheduler_optimizer is not None and wrapped_scheduler_optimizer not in candidates:
        candidates.append(wrapped_scheduler_optimizer)

    for candidate in candidates:
        try:
            setattr(candidate, "_opt_called", True)
        except Exception:
            continue


def run_validation(
    accelerator: Accelerator,
    dataloader: torch.utils.data.DataLoader,
    dataset: torch.utils.data.Dataset,
    model: DiffusionTrainingModule,
    max_val_batches: int = None,
):
    if dataloader is None:
        return None

    was_training = model.training
    model.eval()
    losses = []

    with torch.no_grad():
        for batch_id, data in enumerate(dataloader):
            if max_val_batches is not None and batch_id >= max_val_batches:
                break
            if dataset.load_from_cache:
                loss = model({}, inputs=data)
            else:
                loss = model(data)
            loss_value = accelerator.gather(loss.detach().float().reshape(1)).mean().item()
            losses.append(loss_value)

    if was_training:
        model.train()
    return None if len(losses) == 0 else sum(losses) / len(losses)


def launch_training_task(
    accelerator: Accelerator,
    dataset: torch.utils.data.Dataset,
    model: DiffusionTrainingModule,
    model_logger: ModelLogger,
    learning_rate: float = 1e-5,
    weight_decay: float = 1e-2,
    num_workers: int = 1,
    save_steps: int = None,
    num_epochs: int = 1,
    enable_model_cpu_offload: bool = False,
    enable_optimizer_cpu_offload: bool = False,
    cpu_offload_split_threshold: int = None,
    args = None,
    val_dataset: torch.utils.data.Dataset = None,
):
    if args is not None:
        learning_rate = args.learning_rate
        weight_decay = args.weight_decay
        num_workers = args.dataset_num_workers
        save_steps = args.save_steps
        num_epochs = args.num_epochs
        max_steps = getattr(args, "max_steps", None)
        batch_size = getattr(args, "batch_size_per_gpu", 1)
        enable_model_cpu_offload = args.enable_model_cpu_offload
        enable_optimizer_cpu_offload = args.enable_optimizer_cpu_offload
        cpu_offload_split_threshold = args.cpu_offload_split_threshold
        val_num_workers = args.dataset_num_workers if getattr(args, "val_dataset_num_workers", None) is None else args.val_dataset_num_workers
        val_batch_size = batch_size if getattr(args, "val_batch_size_per_gpu", None) is None else args.val_batch_size_per_gpu
        val_check_steps = getattr(args, "val_check_steps", None)
        max_val_batches = getattr(args, "max_val_batches", None)
    else:
        max_steps = None
        batch_size = 1
        val_num_workers = num_workers
        val_batch_size = 1
        val_check_steps = None
        max_val_batches = None

    optimizer = torch.optim.AdamW(model.trainable_modules(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer)
    train_collate_fn = resolve_collate_fn(dataset, batch_size)
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=train_collate_fn,
        num_workers=num_workers,
    )
    val_dataloader = None if val_dataset is None else torch.utils.data.DataLoader(
        val_dataset,
        batch_size=val_batch_size,
        shuffle=False,
        collate_fn=resolve_collate_fn(val_dataset, val_batch_size),
        num_workers=val_num_workers,
    )
    wandb_run = maybe_init_wandb(accelerator, args, model_logger.output_path, train_dataset=dataset, val_dataset=val_dataset)

    if enable_model_cpu_offload:
        prepared = [optimizer, dataloader]
        if val_dataloader is not None:
            prepared.append(val_dataloader)
        prepared.append(scheduler)
        prepared = accelerator.prepare(*prepared)
        optimizer = prepared[0]
        dataloader = prepared[1]
        if val_dataloader is not None:
            val_dataloader = prepared[2]
            scheduler = prepared[3]
        else:
            scheduler = prepared[2]
        model.pipe.device = accelerator.device
        offload_manager = OffloadTrainingManager(model, accelerator.device, enable_optimizer_cpu_offload, cpu_offload_split_threshold)
    else:
        model.to(device=accelerator.device)
        prepared = [model, optimizer, dataloader]
        if val_dataloader is not None:
            prepared.append(val_dataloader)
        prepared.append(scheduler)
        prepared = accelerator.prepare(*prepared)
        model = prepared[0]
        optimizer = prepared[1]
        dataloader = prepared[2]
        if val_dataloader is not None:
            val_dataloader = prepared[3]
            scheduler = prepared[4]
        else:
            scheduler = prepared[3]

    maybe_load_training_state(accelerator, args)
    initialize_deepspeed_gradient_checkpointing(accelerator)
    steps_per_epoch = len(dataloader)
    start_epoch, resume_batches_in_epoch = resolve_resume_position(model_logger, steps_per_epoch)
    if model_logger.num_steps > 0:
        accelerator.print(
            f"[resume] exact dataloader resume enabled: "
            f"completed_steps={model_logger.num_steps}, steps_per_epoch={steps_per_epoch}, "
            f"start_epoch={start_epoch}, skip_batches_in_epoch={resume_batches_in_epoch}"
        )
    if max_steps is not None and model_logger.num_steps >= max_steps:
        accelerator.print(f"[train] max_steps={max_steps} already reached; skipping training loop.")

    stop_training = max_steps is not None and model_logger.num_steps >= max_steps
    for epoch_id in range(start_epoch, num_epochs):
        if stop_training:
            break
        epoch_dataloader = dataloader
        pbar_initial = 0
        if epoch_id == start_epoch and resume_batches_in_epoch > 0:
            epoch_dataloader = accelerator.skip_first_batches(dataloader, num_batches=resume_batches_in_epoch)
            pbar_initial = resume_batches_in_epoch
        if hasattr(epoch_dataloader, "set_epoch"):
            epoch_dataloader.set_epoch(epoch_id)
        train_pbar = tqdm(
            epoch_dataloader,
            disable=not accelerator.is_main_process,
            dynamic_ncols=True,
            desc=f"train {epoch_id + 1}/{num_epochs}",
            initial=pbar_initial,
            total=steps_per_epoch,
        )
        for data in train_pbar:
            with accelerator.accumulate(model):
                if dataset.load_from_cache:
                    loss = model({}, inputs=data)
                else:
                    loss = model(data)
                accelerator.backward(loss)
                if enable_model_cpu_offload:
                    offload_manager.after_backward()
                optimizer.step()
                mark_optimizer_step_for_scheduler(optimizer, scheduler)
                scheduler.step()
                optimizer.zero_grad()
                model_logger.on_step_end(accelerator, model, save_steps, loss=loss)
                if save_steps is not None and model_logger.num_steps % save_steps == 0:
                    maybe_save_training_state(accelerator, args, model_logger)
                loss_value = accelerator.gather(loss.detach().float().reshape(1)).mean().item()
                maybe_log_wandb(
                    wandb_run,
                    model_logger.num_steps,
                    {
                        "train/loss": loss_value,
                        "train/epoch": epoch_id,
                        "train/lr": scheduler.get_last_lr()[0],
                    },
                )
                if max_steps is not None and model_logger.num_steps >= max_steps:
                    stop_training = True
            if val_dataloader is not None and val_check_steps is not None and model_logger.num_steps % val_check_steps == 0:
                accelerator.wait_for_everyone()
                val_loss = run_validation(
                    accelerator=accelerator,
                    dataloader=val_dataloader,
                    dataset=val_dataset,
                    model=model,
                    max_val_batches=max_val_batches,
                )
                accelerator.print(f"[validation] step={model_logger.num_steps} val_loss={val_loss}")
                maybe_log_wandb(
                    wandb_run,
                    model_logger.num_steps,
                    {
                        "val/loss": val_loss,
                        "val/epoch": epoch_id,
                    },
                )
            if stop_training:
                accelerator.print(f"[train] reached max_steps={max_steps}; stopping after step={model_logger.num_steps}")
                break
        if stop_training:
            break
        if save_steps is None:
            model_logger.on_epoch_end(accelerator, model, epoch_id)
        if val_dataloader is not None and val_check_steps is None:
            accelerator.wait_for_everyone()
            val_loss = run_validation(
                accelerator=accelerator,
                dataloader=val_dataloader,
                dataset=val_dataset,
                model=model,
                max_val_batches=max_val_batches,
            )
            accelerator.print(f"[validation] epoch={epoch_id} val_loss={val_loss}")
            maybe_log_wandb(
                wandb_run,
                model_logger.num_steps,
                {
                    "val/loss": val_loss,
                    "val/epoch": epoch_id,
                },
            )

    model_logger.on_training_end(accelerator, model, save_steps)
    if save_steps is not None and model_logger.num_steps % save_steps != 0:
        maybe_save_training_state(accelerator, args, model_logger)
    if wandb_run is not None:
        wandb_run.finish()


def launch_data_process_task(
    accelerator: Accelerator,
    dataset: torch.utils.data.Dataset,
    model: DiffusionTrainingModule,
    model_logger: ModelLogger,
    num_workers: int = 8,
    args = None,
    val_dataset: torch.utils.data.Dataset = None,
):
    if args is not None:
        num_workers = args.dataset_num_workers
        enable_model_cpu_offload = args.enable_model_cpu_offload
        enable_optimizer_cpu_offload = args.enable_optimizer_cpu_offload
        cpu_offload_split_threshold = args.cpu_offload_split_threshold
        
    dataloader = torch.utils.data.DataLoader(dataset, shuffle=False, collate_fn=lambda x: x[0], num_workers=num_workers)
    if enable_model_cpu_offload:
        dataloader = accelerator.prepare(dataloader)
        offload_manager = OffloadTrainingManager(model, accelerator.device, enable_optimizer_cpu_offload, cpu_offload_split_threshold)
        model.pipe.device = accelerator.device
    else:
        model.to(device=accelerator.device)
        model, dataloader = accelerator.prepare(model, dataloader)
    
    cache_pbar = tqdm(
        dataloader,
        disable=not accelerator.is_main_process,
        dynamic_ncols=True,
        desc="cache",
    )
    for data_id, data in enumerate(cache_pbar):
        with accelerator.accumulate(model):
            with torch.no_grad():
                folder = os.path.join(model_logger.output_path, str(accelerator.process_index))
                os.makedirs(folder, exist_ok=True)
                save_path = os.path.join(model_logger.output_path, str(accelerator.process_index), f"{data_id}.pth")
                data = model(data)
                torch.save(data, save_path)
                if enable_model_cpu_offload:
                    offload_manager.after_backward()

def initialize_deepspeed_gradient_checkpointing(accelerator: Accelerator):
    if getattr(accelerator.state, "deepspeed_plugin", None) is not None:
        ds_config = accelerator.state.deepspeed_plugin.deepspeed_config
        if "activation_checkpointing" in ds_config:
            import deepspeed
            act_config = ds_config["activation_checkpointing"]
            deepspeed.checkpointing.configure(
                mpu_=None, 
                partition_activations=act_config.get("partition_activations", False),
                checkpoint_in_cpu=act_config.get("cpu_checkpointing", False),
                contiguous_checkpointing=act_config.get("contiguous_memory_optimization", False)
            )
        else:
            print("Do not find activation_checkpointing config in deepspeed config, skip initializing deepspeed gradient checkpointing.")
