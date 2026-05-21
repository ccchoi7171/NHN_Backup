from __future__ import annotations

"""Wan 비디오 outpainting 전용 custom inference entrypoint.

이 파일은 CLI/entrypoint surface만 유지하고, 실제 round/tile orchestration은
`infer_runtime.py` 및 분리된 helper modules로 위임한다.
"""

import argparse
import random
import sys
from pathlib import Path

THIS_FILE = Path(__file__).resolve()
DIFFSYNTH_ROOT = THIS_FILE.parents[3]
if str(DIFFSYNTH_ROOT) not in sys.path:
    sys.path.insert(0, str(DIFFSYNTH_ROOT))

import torch

from examples.wanvideo_outpaint.common_cli import add_sam_layout_arguments, load_geometry_defaults
from examples.wanvideo_outpaint.common_runtime import ensure_imageio_stub

CANONICAL_GEOMETRY, format_hw = load_geometry_defaults(DIFFSYNTH_ROOT)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Wan video outpainting custom inference entrypoint "
            f"(internal canvas {format_hw(CANONICAL_GEOMETRY.internal_canvas_size_hw)}, "
            f"export {format_hw(CANONICAL_GEOMETRY.export_size_hw)})"
        )
    )
    parser.add_argument("--source_video", type=str, required=True)
    parser.add_argument("--prompt", type=str, required=True)
    parser.add_argument("--negative_prompt", type=str, default="")
    parser.add_argument("--output_path", type=str, required=True)
    parser.add_argument("--debug_dir", type=str, default=None)

    parser.add_argument("--model_id", type=str, default="Wan-AI/Wan2.1-T2V-1.3B", help="repo-local bundle가 없을 때만 쓰는 remote stock model id fallback")
    parser.add_argument("--model_path", action="append", default=[], help="local model file/dir path. 비우면 repo-local bundle, 없으면 remote fallback을 사용한다")
    parser.add_argument("--tokenizer_path", type=str, default=None, help="local tokenizer path. 없으면 repo-local bundle, 그다음 stock tokenizer를 사용한다")
    add_sam_layout_arguments(
        parser,
        default_checkpoint=None,
        checkpoint_help_suffix=(
            "frozen Segment Anything checkpoint path. "
            "SAM-backed layout conditioning의 canonical inference path에서 필요하다."
        ),
    )
    parser.add_argument(
        "--checkpoint_path",
        "--adapter_checkpoint_path",
        dest="checkpoint_path",
        type=str,
        default=None,
        help=(
            "train.py가 저장한 outpaint checkpoint path. "
            "adapter_only payload면 dit_adapters + layout_encoder(SAM/QFormer stack) + rre_encoder를 "
            "stock bundle 위에 덧씌우고, full_dit payload도 지원한다."
        ),
    )
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="single GPU면 직접 사용하고, torchrun 분산 실행이면 각 rank가 local_rank GPU를 사용한다")
    parser.add_argument("--torch_dtype", type=str, default="auto")

    parser.add_argument("--num_frames", type=int, default=81)
    parser.add_argument(
        "--target_fps",
        type=float,
        default=16.0,
        help="legacy no-op option kept for CLI compatibility. Inference now uses contiguous source frames from clip_start.",
    )
    parser.add_argument(
        "--start_time",
        type=float,
        default=None,
        help="legacy convenience option. 주어지면 round(start_time * source_fps)로 clip_start frame을 계산한 뒤 contiguous 81 frames를 사용한다.",
    )
    parser.add_argument(
        "--clip_start",
        type=int,
        default=None,
        help="source-frame start index. 비우면 0에서 시작해 contiguous num_frames를 사용한다.",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=None,
        help="output fps override. 없으면 source video fps를 사용한다.",
    )
    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument(
        "--final_canvas_size",
        type=str,
        default=format_hw(CANONICAL_GEOMETRY.export_size_hw),
        help="최종 저장 해상도(HxW). canonical default는 1080x1920이며, 내부 generation canvas는 geometry authority에 따라 정렬된다.",
    )
    parser.add_argument(
        "--canvas_size",
        action="append",
        default=[],
        help="internal round canvas size list(HxW). 마지막 round는 final_canvas_size에서 유도되는 canonical internal canvas와 일치해야 한다.",
    )
    parser.add_argument("--tile_size", type=int, nargs=2, default=CANONICAL_GEOMETRY.tile_size_hw, metavar=("H", "W"))
    parser.add_argument("--overlap", type=int, default=CANONICAL_GEOMETRY.tile_overlap)
    parser.add_argument("--tile_batch_size", type=int, default=1, help="per-device tile batch size. multi-GPU inference에서는 각 rank가 이 개수만큼 타일을 병렬 처리한다")
    parser.add_argument("--num_inference_steps", type=int, default=30)
    parser.add_argument("--sigma_shift", type=float, default=5.0)
    parser.add_argument("--cfg_scale", type=float, default=1.0)
    parser.add_argument(
        "--seam_sync_strength",
        type=float,
        default=None,
        help="overlap-only latent synchronization strength for inference-time seam correction. If omitted, infer_runtime uses the default value 0.5.",
    )
    parser.add_argument(
        "--skip_empty_tiles",
        action="store_true",
        default=bool(CANONICAL_GEOMETRY.skip_empty_tiles),
        help="known overlap가 전혀 없는 tile을 생략한다. canonical production default는 false이며, 명시적으로 켠 경우에만 빈 tile을 건너뛴다.",
    )
    parser.add_argument(
        "--disable_skip_empty_tiles",
        dest="skip_empty_tiles",
        action="store_false",
        help="빈 tile도 모두 유지한다. canonical production default이며, large canvas / multi-round 확장에 더 안전하다.",
    )
    parser.add_argument("--use_gradient_checkpointing", action="store_true", default=False)
    parser.add_argument("--use_gradient_checkpointing_offload", action="store_true", default=False)
    parser.add_argument("--distributed_backend", type=str, default="nccl", help="multi-GPU launch backend. 일반적으로 CUDA는 nccl")
    parser.add_argument("--distributed_timeout_minutes", type=int, default=30)

    parser.add_argument("--vae_tiled", action="store_true", default=False)
    parser.add_argument("--vae_tile_size", type=int, nargs=2, default=(34, 34), metavar=("H", "W"))
    parser.add_argument("--vae_tile_stride", type=int, nargs=2, default=(18, 16), metavar=("H", "W"))
    return parser


def main() -> None:
    ensure_imageio_stub()
    args = build_parser().parse_args()
    from examples.wanvideo_outpaint.inference.infer_runtime import infer

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    infer(args)


if __name__ == "__main__":
    main()
