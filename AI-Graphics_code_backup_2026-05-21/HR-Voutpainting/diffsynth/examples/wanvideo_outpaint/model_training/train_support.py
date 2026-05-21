from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

THIS_FILE = Path(__file__).resolve()
DIFFSYNTH_ROOT = THIS_FILE.parents[3]
if str(DIFFSYNTH_ROOT) not in sys.path:
    sys.path.insert(0, str(DIFFSYNTH_ROOT))

from examples.wanvideo_outpaint.common_layout_contract import (
    LAYOUT_CONTRACT_VERSION,
    LAYOUT_ENCODER_ARCHITECTURE,
    assert_supported_layout_checkpoint,
)
from examples.wanvideo_outpaint.common_runtime import ensure_dir

try:
    import accelerate
except ModuleNotFoundError:
    accelerate = None  # type: ignore[assignment]

import torch


ModelConfig = None
WanVideoOutpaintPipeline = None


def lazy_import_diffsynth() -> tuple[Any, Any]:
    global ModelConfig, WanVideoOutpaintPipeline
    if ModelConfig is None or WanVideoOutpaintPipeline is None:
        from diffsynth.core.loader.config import ModelConfig as _ModelConfig
        from diffsynth.pipelines.wan_video_outpaint import WanVideoOutpaintPipeline as _WanVideoOutpaintPipeline
        ModelConfig = _ModelConfig
        WanVideoOutpaintPipeline = _WanVideoOutpaintPipeline
    return ModelConfig, WanVideoOutpaintPipeline


@dataclass
class ResumeState:
    global_step: int = 0
    micro_step: int = 0
    optimizer_state: Optional[Dict[str, Any]] = None
    wandb_run_id: Optional[str] = None
    wandb_project: Optional[str] = None
    wandb_entity: Optional[str] = None
    wandb_run_name: Optional[str] = None


class OutpaintTrainModule(torch.nn.Module):
    """Single training wrapper owned by Accelerate/DDP.

    DiffSynth Wan keeps distributed wrapping at the top-level training module
    rather than wrapping each pipeline submodule separately. The forward path
    always delegates to `pipe.compute_training_loss(**batch)`.
    """

    def __init__(self, pipe: WanVideoOutpaintPipeline):
        super().__init__()
        self.pipe = pipe
        self.dit = pipe.dit
        self.layout_encoder = pipe.layout_encoder
        self.rre_encoder = pipe.rre_encoder
        self.rre_fusion = pipe.rre_fusion
        self.motion_controller = pipe.motion_controller

    def sync_pipe_modules(self) -> WanVideoOutpaintPipeline:
        self.pipe.dit = self.dit
        self.pipe.layout_encoder = self.layout_encoder
        self.pipe.rre_encoder = self.rre_encoder
        self.pipe.rre_fusion = self.rre_fusion
        self.pipe.motion_controller = self.motion_controller
        return self.pipe

    def forward(
        self,
        batch: Mapping[str, Any],
        *,
        use_gradient_checkpointing: bool,
        use_gradient_checkpointing_offload: bool,
    ) -> torch.Tensor:
        pipe = self.sync_pipe_modules()
        return pipe.compute_training_loss(
            **batch,
            use_gradient_checkpointing=use_gradient_checkpointing,
            use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
        )


def mean_loss_for_logging(loss: torch.Tensor, accelerator: accelerate.Accelerator) -> float:
    tensor = loss.detach().to(device=accelerator.device, dtype=torch.float32).reshape(1)
    gathered = accelerator.gather(tensor)
    return float(gathered.mean().item())


def unwrap_train_module(train_module: torch.nn.Module, accelerator: accelerate.Accelerator) -> OutpaintTrainModule:
    module = accelerator.unwrap_model(train_module)
    if not isinstance(module, OutpaintTrainModule):
        raise TypeError(f'Expected OutpaintTrainModule after unwrap, got {type(module)!r}')
    return module


def collect_trainable_parameters(module: torch.nn.Module) -> List[torch.nn.Parameter]:
    return [param for param in module.parameters() if param.requires_grad]


def _freeze_module(module: Optional[torch.nn.Module]) -> None:
    if module is None:
        return
    module.eval()
    module.requires_grad_(False)
    for parameter in module.parameters():
        parameter.grad = None


def _set_dit_mode_for_trainable_subset(
    dit: Optional[torch.nn.Module],
    *,
    train_base_dit: bool,
) -> None:
    if dit is None:
        return
    if train_base_dit:
        dit.train()
        return

    dit.eval()
    blocks = getattr(dit, "blocks", None)
    if blocks is None:
        return
    for block in blocks:
        layout_attn = getattr(block, "layout_attn", None)
        if layout_attn is not None:
            layout_attn.train()


def configure_trainable_modules(pipe: WanVideoOutpaintPipeline, trainable_patterns: Sequence[str]) -> Tuple[int, int, List[str]]:
    """Select trainable parameters by substring match.

    Default policy:
    - keep the text encoder and VAE frozen
    - train only the matched subset of DiT, layout encoder, or RRE encoder parameters
    """
    _freeze_module(pipe.text_encoder)
    _freeze_module(pipe.vae)
    _freeze_module(pipe.motion_controller)

    module_map = {
        "dit": pipe.dit,
        "layout_encoder": pipe.layout_encoder,
        "rre_encoder": pipe.rre_encoder,
        "motion_controller": pipe.motion_controller,
    }
    named_params: List[Tuple[str, torch.nn.Parameter]] = []
    for prefix, module in module_map.items():
        if module is None:
            continue
        for name, param in module.named_parameters():
            full_name = f"{prefix}.{name}"
            param.requires_grad = False
            named_params.append((full_name, param))

    matched_names: List[str] = []
    for full_name, param in named_params:
        if any(pattern in full_name for pattern in trainable_patterns):
            param.requires_grad = True
            matched_names.append(full_name)

    total_params = sum(param.numel() for _, param in named_params)
    trainable_params = sum(param.numel() for _, param in named_params if param.requires_grad)
    train_base_dit = any(
        name.startswith("dit.")
        and ".layout_attn." not in name
        and not name.endswith("layout_alpha")
        for name in matched_names
    )

    if trainable_params == 0:
        raise ValueError(
            "No trainable parameters matched. "
            f"patterns={list(trainable_patterns)}"
        )

    _set_dit_mode_for_trainable_subset(pipe.dit, train_base_dit=train_base_dit)
    if pipe.layout_encoder is not None:
        pipe.layout_encoder.train()
    if pipe.rre_encoder is not None:
        pipe.rre_encoder.train()

    return trainable_params, total_params, matched_names


def _assert_supported_layout_checkpoint(state: Mapping[str, Any]) -> None:
    assert_supported_layout_checkpoint(state, consumer="training")


def save_checkpoint(
    checkpoint_path: Path,
    accelerator: accelerate.Accelerator,
    train_module: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    global_step: int,
    micro_step: int,
    args: argparse.Namespace,
) -> None:
    ensure_dir(checkpoint_path.parent)
    accelerator.wait_for_everyone()
    if not accelerator.is_main_process:
        return

    base_module = unwrap_train_module(train_module, accelerator)
    pipe = base_module.sync_pipe_modules()
    dit = pipe.dit
    layout_encoder = pipe.layout_encoder
    rre_encoder = pipe.rre_encoder

    adapter_state: Optional[Dict[str, torch.Tensor]] = None
    full_dit_state: Optional[Dict[str, torch.Tensor]] = None
    if dit is not None:
        dit_state = dit.state_dict()
        adapter_state = {
            key: value
            for key, value in dit_state.items()
            if ".layout_attn." in key or key.startswith("layout_attn.") or key.endswith("layout_alpha")
        }
        if args.save_full_dit:
            full_dit_state = dit_state

    payload = {
        "global_step": int(global_step),
        "micro_step": int(micro_step),
        "checkpoint_format": "full_dit" if args.save_full_dit else "adapter_only",
        "layout_contract_version": int(getattr(pipe, "layout_contract_version", LAYOUT_CONTRACT_VERSION)),
        "layout_encoder_architecture": str(getattr(pipe, "layout_encoder_architecture", LAYOUT_ENCODER_ARCHITECTURE)),
        "seam_sync_strength": float(getattr(pipe, "seam_sync_strength", 0.0)),
        "config": vars(args),
        "optimizer": optimizer.state_dict(),
        "dit_adapters": adapter_state,
        "dit_full": full_dit_state,
        "layout_encoder": None if layout_encoder is None else layout_encoder.state_dict(),
        "rre_encoder": None if rre_encoder is None else rre_encoder.state_dict(),
        "wandb": {
            "run_id": getattr(args, "_wandb_run_id", None),
            "project": getattr(args, "wandb_project", None),
            "entity": getattr(args, "wandb_entity", None),
            "run_name": getattr(args, "wandb_run_name", None),
        },
    }
    accelerator.save(payload, str(checkpoint_path))


def load_checkpoint_if_available(
    checkpoint_path: Optional[Path],
    train_module: OutpaintTrainModule,
) -> ResumeState:
    if checkpoint_path is None:
        return ResumeState()

    state = torch.load(checkpoint_path, map_location="cpu")
    pipe = train_module.sync_pipe_modules()
    dit = pipe.dit
    layout_encoder = pipe.layout_encoder
    rre_encoder = pipe.rre_encoder
    pipe.configure_layout_attention_runtime(
        seam_sync_strength=float(state.get("seam_sync_strength", getattr(pipe, "seam_sync_strength", 0.0))),
    )
    _assert_supported_layout_checkpoint(state)

    if dit is not None:
        if state.get("dit_full") is not None:
            dit.load_state_dict(state["dit_full"], strict=False)
        elif state.get("dit_adapters") is not None:
            dit.load_state_dict(state["dit_adapters"], strict=False)
    if layout_encoder is not None and state.get("layout_encoder") is not None:
        layout_encoder.load_state_dict(state["layout_encoder"], strict=True)
    if rre_encoder is not None and state.get("rre_encoder") is not None:
        rre_encoder.load_state_dict(state["rre_encoder"], strict=True)
    wandb_state = state.get("wandb") or {}

    return ResumeState(
        global_step=int(state.get("global_step", state.get("step", 0))),
        micro_step=int(state.get("micro_step", 0)),
        optimizer_state=state.get("optimizer"),
        wandb_run_id=wandb_state.get("run_id"),
        wandb_project=wandb_state.get("project"),
        wandb_entity=wandb_state.get("entity"),
        wandb_run_name=wandb_state.get("run_name"),
    )
