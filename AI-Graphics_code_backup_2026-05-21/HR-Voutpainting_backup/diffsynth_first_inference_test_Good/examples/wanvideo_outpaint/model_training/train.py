from __future__ import annotations

"""Wan 비디오 outpainting 전용 custom training entrypoint.

이 파일은 CLI/entrypoint surface만 유지하고, 실제 orchestration은
`train_runtime.py` 및 분리된 support modules로 위임한다.
"""

import argparse
import importlib.util
import os
import random
import sys
from pathlib import Path
from typing import Optional

THIS_FILE = Path(__file__).resolve()
DIFFSYNTH_ROOT = THIS_FILE.parents[3]
if str(DIFFSYNTH_ROOT) not in sys.path:
    sys.path.insert(0, str(DIFFSYNTH_ROOT))

import torch

from examples.wanvideo_outpaint.common_runtime import ensure_imageio_stub


def _load_geometry_defaults():
    geometry_path = DIFFSYNTH_ROOT / "diffsynth" / "pipelines" / "wan_video_outpaint_geometry.py"
    spec = importlib.util.spec_from_file_location("hrvo_wan_video_outpaint_geometry", geometry_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load geometry authority module: {geometry_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.DEFAULT_OUTPAINT_GEOMETRY, module.format_hw


CANONICAL_GEOMETRY, format_hw = _load_geometry_defaults()


def _repo_local_wan_bundle_root() -> Optional[Path]:
    bundle = DIFFSYNTH_ROOT / "models" / "Wan-AI" / "Wan2.1-T2V-1.3B"
    required = [
        bundle / "diffusion_pytorch_model.safetensors",
        bundle / "models_t5_umt5-xxl-enc-bf16.pth",
        bundle / "Wan2.1_VAE.pth",
        bundle / "google" / "umt5-xxl" / "tokenizer.json",
    ]
    return bundle if all(path.exists() for path in required) else None


def _repo_local_default_model_paths() -> list[str]:
    bundle = _repo_local_wan_bundle_root()
    if bundle is None:
        return []
    return [
        str(bundle / "diffusion_pytorch_model.safetensors"),
        str(bundle / "models_t5_umt5-xxl-enc-bf16.pth"),
        str(bundle / "Wan2.1_VAE.pth"),
    ]


def _repo_local_default_tokenizer_path() -> Optional[str]:
    bundle = _repo_local_wan_bundle_root()
    if bundle is None:
        return None
    return str(bundle / "google" / "umt5-xxl")


# -----------------------------------------------------------------------------
# W&B local defaults
# -----------------------------------------------------------------------------
WANDB_DEFAULTS = {
    "enabled": False,
    "api_key": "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",
    "project": "HighResolution-VideoOutpainting",
    "entity": None,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Wan video outpainting custom training entrypoint "
            f"(canonical internal canvas {format_hw(CANONICAL_GEOMETRY.internal_canvas_size_hw)}, "
            f"export {format_hw(CANONICAL_GEOMETRY.export_size_hw)})"
        )
    )
    parser.add_argument("--dataset_metadata_path", type=str, required=True, help="CSV metadata path. `video_path|video`, `caption|prompt` alias를 지원한다.")
    parser.add_argument("--dataset_base_path", type=str, default=None, help="상대 video path 해석용 base path")
    parser.add_argument("--validation_metadata_path", type=str, default=None, help="validation CSV path. 비우면 train.csv와 같은 폴더의 validation.csv를 자동 탐색한다")
    parser.add_argument("--validation_base_path", type=str, default=None, help="validation 상대 video path 해석용 base path. 비우면 dataset_base_path를 재사용한다")
    parser.add_argument("--output_dir", type=str, required=True, help="metrics / checkpoint / debug output root")

    parser.add_argument("--model_id", type=str, default="Wan-AI/Wan2.1-T2V-1.3B", help="repo-local bundle가 없을 때만 쓰는 remote stock model id fallback")
    parser.add_argument("--model_path", action="append", default=None, help="local model file/dir path. 여러 번 지정 가능하며, 비우면 train.py가 repo-local Wan bundle 기본값을 채운다.")
    parser.add_argument("--tokenizer_path", type=str, default=None, help="local tokenizer path. 비우면 train.py가 repo-local Wan tokenizer 기본값을 채운다.")

    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="single-process preferred device. accelerate multi-process launch에서는 accelerator.device가 우선한다")
    parser.add_argument("--torch_dtype", type=str, default="auto", help="auto|bf16|fp16|fp32")
    parser.add_argument("--height", type=int, default=CANONICAL_GEOMETRY.tile_size_hw[0], help="target tile height")
    parser.add_argument("--width", type=int, default=CANONICAL_GEOMETRY.tile_size_hw[1], help="target tile width")
    parser.add_argument("--num_frames", type=int, default=81)
    parser.add_argument(
        "--target_fps",
        type=float,
        default=16.0,
        help="legacy no-op option kept for CLI compatibility. Training now samples contiguous 81-frame clips from random source-frame starts.",
    )
    parser.add_argument(
        "--sample_size",
        type=int,
        nargs=2,
        default=CANONICAL_GEOMETRY.internal_canvas_size_hw,
        metavar=("H", "W"),
        help="working canvas size after the canonical no-resize preparation path (1080x1920 export clips are replicate-padded to 1088x1920 internal canvas)",
    )
    parser.add_argument(
        "--anchor_size",
        type=int,
        nargs=4,
        default=CANONICAL_GEOMETRY.anchor_size,
        metavar=("H0", "H1", "W0", "W1"),
        help="dynamic anchor size range in H0 H1 W0 W1 order",
    )
    parser.add_argument(
        "--overlap_ratio",
        type=float,
        nargs=4,
        default=CANONICAL_GEOMETRY.overlap_ratio,
        metavar=("MIN_H", "MAX_H", "MIN_W", "MAX_W"),
        help=(
            "anchor/target overlap ratio sampling range. "
            f"Actual sampled overlap is additionally constrained to a canonical minimum of {CANONICAL_GEOMETRY.tile_overlap}px per axis."
        ),
    )

    parser.add_argument("--batch_size", type=int, default=1, help="per-process/per-device batch size. 실제 global batch는 batch_size * num_processes * gradient_accumulation_steps")
    parser.add_argument("--max_train_steps", type=int, default=100)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--learning_rate", type=float, default=5e-5)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--validation_every", type=int, default=250, help="optimizer/global_step 기준 validation 주기. 0이면 validation 비활성화")
    parser.add_argument("--validation_num_samples", type=int, default=4, help="validation.csv에서 고정 subset으로 유지할 global clip 수")
    parser.add_argument("--validation_batch_size", type=int, default=1, help="validation per-process batch size")
    parser.add_argument("--validation_seed_offset", type=int, default=100000, help="fixed validation subset 선택 + validation sample_seed 생성용 seed offset")
    parser.add_argument("--stochastic_validation", action="store_true", default=False, help="기본 fixed subset 대신 매 validation마다 subset과 sample_seed를 다시 뽑는다")

    parser.add_argument("--log_every", type=int, default=1, help="metrics.jsonl 기록 주기. global_step 기준")
    parser.add_argument("--save_every", type=int, default=0, help="0이면 중간 checkpoint를 저장하지 않는다")
    parser.add_argument("--resume_checkpoint", type=str, default=None, help="resume할 checkpoint 경로. 저장/복구 기준은 global_step이다")
    parser.add_argument("--save_full_dit", action="store_true", default=False, help="기본 adapter-only checkpoint 대신 full DiT state_dict까지 저장한다")
    parser.add_argument("--dump_first_sample_dir", type=str, default=None, help="첫 batch의 canonical sample / mask / meta dump")
    wandb_group = parser.add_mutually_exclusive_group()
    wandb_group.add_argument("--enable_wandb", dest="enable_wandb", action="store_true", default=bool(WANDB_DEFAULTS["enabled"]), help="Weights & Biases 로깅을 켠다. 기본값은 train.py의 WANDB_DEFAULTS를 따른다.")
    wandb_group.add_argument("--disable_wandb", dest="enable_wandb", action="store_false", help="train.py 기본값과 무관하게 W&B 로깅을 끈다.")
    parser.add_argument("--wandb_project", type=str, default=WANDB_DEFAULTS["project"], help="W&B project name. 기본값은 train.py의 WANDB_DEFAULTS를 따른다.")
    parser.add_argument("--wandb_entity", type=str, default=WANDB_DEFAULTS["entity"], help="W&B entity/team. 기본값은 train.py의 WANDB_DEFAULTS를 따른다.")
    parser.add_argument("--wandb_run_name", type=str, default=None, help="W&B run name. 실험별로 CLI에서 직접 지정한다.")

    parser.add_argument("--use_gradient_checkpointing", action="store_true", default=False)
    parser.add_argument("--use_gradient_checkpointing_offload", action="store_true", default=False)
    parser.add_argument("--find_unused_parameters", action="store_true", default=False, help="Accelerate DDP kwargs flag. 일부 선택적 branch가 미사용 파라미터를 만들 수 있을 때만 켠다")

    parser.add_argument("--vae_tiled", action="store_true", default=False, help="VAE encode/decode를 tiled mode로 강제")
    parser.add_argument("--vae_tile_size", type=int, nargs=2, default=(34, 34), metavar=("H", "W"))
    parser.add_argument("--vae_tile_stride", type=int, nargs=2, default=(18, 16), metavar=("H", "W"))

    layout_group = parser.add_mutually_exclusive_group()
    layout_group.add_argument("--enable_layout_attn", action="store_true", default=True)
    layout_group.add_argument("--disable_layout_attn", dest="enable_layout_attn", action="store_false")
    parser.add_argument(
        "--trainable_pattern",
        action="append",
        default=[],
        help="학습할 파라미터 substring. 여러 번 주면 OR 매칭된다. 기본값은 layout branch 위주다.",
    )
    return parser


def main() -> None:
    ensure_imageio_stub()
    args = build_parser().parse_args()
    if not args.model_path:
        args.model_path = _repo_local_default_model_paths()
    if args.tokenizer_path is None:
        args.tokenizer_path = _repo_local_default_tokenizer_path()
    from examples.wanvideo_outpaint.model_training.train_runtime import train

    if WANDB_DEFAULTS["api_key"]:
        os.environ.setdefault("WANDB_API_KEY", str(WANDB_DEFAULTS["api_key"]))
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    train(args)


if __name__ == "__main__":
    main()
