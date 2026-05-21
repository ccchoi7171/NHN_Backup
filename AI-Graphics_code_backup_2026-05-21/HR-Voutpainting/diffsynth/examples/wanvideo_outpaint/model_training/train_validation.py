from __future__ import annotations

import argparse
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

THIS_FILE = Path(__file__).resolve()
DIFFSYNTH_ROOT = THIS_FILE.parents[3]
if str(DIFFSYNTH_ROOT) not in sys.path:
    sys.path.insert(0, str(DIFFSYNTH_ROOT))

try:
    import accelerate
except ModuleNotFoundError:
    accelerate = None  # type: ignore[assignment]

import torch

from examples.wanvideo_outpaint.common_runtime import TemporalSamplingError
from examples.wanvideo_outpaint.model_training.train_batch import build_manual_training_batch
from examples.wanvideo_outpaint.model_training.train_support import unwrap_train_module


@dataclass
class ValidationItem:
    row: Dict[str, Any]
    row_index: int
    sample_seed: int


@dataclass
class ValidationSummary:
    loss: float
    num_samples: int
    known_ratio_mean: float


def build_validation_plan(
    rows: Sequence[Mapping[str, Any]],
    *,
    num_samples: int,
    base_seed: int,
    stochastic: bool,
    step_seed: Optional[int] = None,
) -> List[ValidationItem]:
    if len(rows) == 0 or num_samples <= 0:
        return []

    rng_seed = int(base_seed if not stochastic else (step_seed if step_seed is not None else base_seed))
    rng = random.Random(rng_seed)
    indexed_rows = [(row_index, dict(row)) for row_index, row in enumerate(rows)]
    if len(indexed_rows) >= num_samples:
        chosen = rng.sample(indexed_rows, k=num_samples)
    else:
        chosen = [indexed_rows[rng.randrange(len(indexed_rows))] for _ in range(num_samples)]

    # validation sample_seed도 subset 선택 시점에 고정해서 step 간 loss 비교가 가능하도록 만든다.
    plan: List[ValidationItem] = []
    for item_offset, (row_index, row) in enumerate(chosen):
        plan.append(
            ValidationItem(
                row=row,
                row_index=int(row_index),
                sample_seed=int(rng_seed + 10_000 + item_offset),
            )
        )
    return plan


def resolve_validation_metadata_path(
    train_metadata_path: Path,
    explicit_validation_path: Optional[str],
) -> Optional[Path]:
    if explicit_validation_path is not None:
        validation_path = Path(explicit_validation_path)
        if not validation_path.exists():
            raise FileNotFoundError(f"validation metadata path does not exist: {validation_path}")
        return validation_path
    sibling = train_metadata_path.with_name("validation.csv")
    if sibling.exists() and sibling != train_metadata_path:
        return sibling
    return None


def set_outpaint_module_mode(pipe: WanVideoOutpaintPipeline, training: bool) -> None:
    for module in (pipe.dit, pipe.layout_encoder, pipe.rre_encoder, pipe.rre_fusion):
        if module is not None:
            module.train(training)
    if pipe.text_encoder is not None:
        pipe.text_encoder.eval()
    if pipe.vae is not None:
        pipe.vae.eval()
    if pipe.motion_controller is not None:
        pipe.motion_controller.eval()


def run_validation(
    train_module: torch.nn.Module,
    validation_items: Sequence[ValidationItem],
    *,
    dataset_base_path: Optional[Path],
    args: argparse.Namespace,
    accelerator: accelerate.Accelerator,
    global_step: int,
) -> Optional[ValidationSummary]:
    if len(validation_items) == 0:
        return None

    base_module = unwrap_train_module(train_module, accelerator)
    pipe = base_module.sync_pipe_modules()

    # 기본은 fixed validation subset이다. 모든 process가 같은 subset plan을 공유하고,
    # process-strided 분배로 중복 work를 줄인다. stochastic validation은 옵션으로만 유지한다.
    local_items = list(validation_items[accelerator.process_index::accelerator.num_processes])

    set_outpaint_module_mode(pipe, training=False)
    loss_sum = torch.zeros(1, device=accelerator.device, dtype=torch.float32)
    sample_count = torch.zeros(1, device=accelerator.device, dtype=torch.float32)
    known_sum = torch.zeros(1, device=accelerator.device, dtype=torch.float32)
    token_count = torch.zeros(1, device=accelerator.device, dtype=torch.float32)

    with torch.no_grad():
        for batch_start in range(0, len(local_items), args.validation_batch_size):
            batch_items = local_items[batch_start: batch_start + args.validation_batch_size]
            if not batch_items:
                continue
            try:
                batch = build_manual_training_batch(
                    pipe,
                    [item.row for item in batch_items],
                    dataset_base_path=dataset_base_path,
                    base_sample_seed=args.seed + args.validation_seed_offset,
                    target_fps=float(args.target_fps),
                    sample_seeds=[item.sample_seed for item in batch_items],
                    sample_indices=[item.row_index for item in batch_items],
                )
            except TemporalSamplingError:
                continue
            val_loss = train_module(
                batch.batch,
                use_gradient_checkpointing=False,
                use_gradient_checkpointing_offload=False,
            )
            condition_mask_tokens = batch.batch["condition_mask_tokens"]
            batch_size = len(batch_items)
            loss_sum += val_loss.detach().to(device=accelerator.device, dtype=torch.float32) * float(batch_size)
            sample_count += float(batch_size)
            known_sum += condition_mask_tokens.detach().to(device=accelerator.device, dtype=torch.float32).sum()
            token_count += float(condition_mask_tokens.numel())

    loss_sum = accelerator.reduce(loss_sum, reduction="sum")
    sample_count = accelerator.reduce(sample_count, reduction="sum")
    known_sum = accelerator.reduce(known_sum, reduction="sum")
    token_count = accelerator.reduce(token_count, reduction="sum")

    set_outpaint_module_mode(pipe, training=True)
    if sample_count.item() <= 0:
        return None
    return ValidationSummary(
        loss=float((loss_sum / sample_count.clamp_min(1.0)).item()),
        num_samples=int(sample_count.item()),
        known_ratio_mean=float((known_sum / token_count.clamp_min(1.0)).item()),
    )
