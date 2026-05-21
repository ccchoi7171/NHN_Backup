from __future__ import annotations

import argparse
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

THIS_FILE = Path(__file__).resolve()
DIFFSYNTH_ROOT = THIS_FILE.parents[3]
if str(DIFFSYNTH_ROOT) not in sys.path:
    sys.path.insert(0, str(DIFFSYNTH_ROOT))

from examples.wanvideo_outpaint.common_layout_contract import assert_supported_layout_checkpoint
from examples.wanvideo_outpaint.common_runtime import (
    decode_contiguous_clip,
    ensure_dir,
    ensure_imageio_stub,
    parse_torch_dtype,
    probe_video,
    resolve_wan_model_configs,
    resolve_wan_tokenizer_config,
)
from examples.wanvideo_outpaint.inference.infer_io import (
    crop_video_for_export,
    save_video_ffmpeg,
    write_infer_summary,
    write_round_debug,
)
from examples.wanvideo_outpaint.inference.infer_rounds import run_round
from examples.wanvideo_outpaint.inference.infer_support import (
    cleanup_distributed,
    compute_round_canvas_sizes_for_export_target,
    init_distributed,
    lazy_import_diffsynth,
    parse_hw,
)
from diffsynth.pipelines.wan_video_outpaint_geometry import DEFAULT_OUTPAINT_GEOMETRY, derive_internal_canvas_size_hw

ensure_imageio_stub()

import torch
from tqdm import tqdm


os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ModelConfig = None
ConditionLatentBuilder = None
RoundTileInferenceHelperClass = None
WanVideoOutpaintPipeline = None
WindowRect = None


def _lazy_import_diffsynth() -> None:
    global ModelConfig, ConditionLatentBuilder, RoundTileInferenceHelperClass, WanVideoOutpaintPipeline, WindowRect
    ModelConfig, ConditionLatentBuilder, RoundTileInferenceHelperClass, WanVideoOutpaintPipeline, WindowRect = lazy_import_diffsynth()


def _assert_supported_layout_checkpoint(state: Dict[str, Any]) -> None:
    assert_supported_layout_checkpoint(state, consumer="inference")


def _load_outpaint_checkpoint(
    pipe: Any,
    checkpoint_path: Optional[Path],
) -> Optional[Dict[str, Any]]:
    if checkpoint_path is None:
        return None
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint path does not exist: {checkpoint_path}")

    state = torch.load(checkpoint_path, map_location="cpu")
    if not isinstance(state, dict):
        raise TypeError(f"Unsupported checkpoint payload type: {type(state)!r}")
    pipe.configure_layout_attention_runtime(
        seam_sync_strength=float(state.get("seam_sync_strength", getattr(pipe, "seam_sync_strength", 0.0))),
    )
    _assert_supported_layout_checkpoint(state)

    if pipe.dit is None:
        raise RuntimeError("pipe.dit is not attached.")
    if pipe.layout_encoder is None or pipe.rre_encoder is None or pipe.rre_fusion is None:
        pipe._refresh_outpaint_modules()
    if pipe.layout_encoder is None or pipe.rre_encoder is None or pipe.rre_fusion is None:
        raise RuntimeError("layout modules are not initialized.")

    checkpoint_format = str(state.get("checkpoint_format", "unknown"))
    if state.get("dit_full") is not None:
        dit_result = pipe.dit.load_state_dict(state["dit_full"], strict=False)
        dit_load_mode = "dit_full"
    elif state.get("dit_adapters") is not None:
        dit_result = pipe.dit.load_state_dict(state["dit_adapters"], strict=False)
        dit_load_mode = "dit_adapters"
    else:
        raise KeyError(
            "Checkpoint does not contain any recognized DiT payload. "
            "Expected one of: dit_full, dit_adapters."
        )

    layout_state = state.get("layout_encoder")
    rre_state = state.get("rre_encoder")
    if layout_state is None:
        raise KeyError("Checkpoint is missing layout_encoder state_dict.")
    if rre_state is None:
        raise KeyError("Checkpoint is missing rre_encoder state_dict.")

    layout_result = pipe.layout_encoder.load_state_dict(layout_state, strict=True)
    rre_result = pipe.rre_encoder.load_state_dict(rre_state, strict=True)

    return {
        "path": str(checkpoint_path.resolve()),
        "checkpoint_format": checkpoint_format,
        "dit_load_mode": dit_load_mode,
        "dit_missing_keys_count": int(len(dit_result.missing_keys)),
        "dit_unexpected_keys_count": int(len(dit_result.unexpected_keys)),
        "dit_missing_keys_sample": list(dit_result.missing_keys[:20]),
        "dit_unexpected_keys_sample": list(dit_result.unexpected_keys[:20]),
        "layout_missing_keys_count": int(len(layout_result.missing_keys)),
        "layout_unexpected_keys_count": int(len(layout_result.unexpected_keys)),
        "layout_missing_keys_sample": list(layout_result.missing_keys[:20]),
        "layout_unexpected_keys_sample": list(layout_result.unexpected_keys[:20]),
        "rre_missing_keys_count": int(len(rre_result.missing_keys)),
        "rre_unexpected_keys_count": int(len(rre_result.unexpected_keys)),
        "rre_missing_keys_sample": list(rre_result.missing_keys[:20]),
        "rre_unexpected_keys_sample": list(rre_result.unexpected_keys[:20]),
    }


def infer(args: argparse.Namespace) -> None:
    _lazy_import_diffsynth()
    dist_state = init_distributed(
        args.device,
        backend=args.distributed_backend,
        timeout_minutes=args.distributed_timeout_minutes,
    )
    try:
        device = dist_state.device
        torch_dtype = parse_torch_dtype(args.torch_dtype, device)
        torch.manual_seed(args.seed + dist_state.rank)
        random.seed(args.seed + dist_state.rank)

        output_path = Path(args.output_path)
        if dist_state.is_main_process:
            ensure_dir(output_path.parent)
        debug_dir = Path(args.debug_dir) if args.debug_dir else None
        if debug_dir is not None and dist_state.is_main_process:
            ensure_dir(debug_dir)

        probe = probe_video(Path(args.source_video))
        if args.start_time is not None:
            clip_start = int(round(float(args.start_time) * probe.fps))
        elif args.clip_start is not None:
            clip_start = int(args.clip_start)
        else:
            clip_start = 0
        try:
            decoded = decode_contiguous_clip(
                Path(args.source_video),
                start_frame=clip_start,
                num_frames=int(args.num_frames),
                probe=probe,
            )
        except ValueError as exc:
            raise ValueError(
                f"Could not build a contiguous {int(args.num_frames)}-frame sample for "
                f"source_video={args.source_video} with clip_start={clip_start}."
            ) from exc
        if not args.sam_checkpoint_path:
            raise ValueError(
                "SAM-backed layout conditioning requires --sam_checkpoint_path for inference."
            )
        seam_sync_strength = 0.5 if args.seam_sync_strength is None else float(args.seam_sync_strength)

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
            enable_layout_attn=True,
            seam_sync_strength=seam_sync_strength,
        )
        pipe.configure_layout_backbone(
            sam_checkpoint_path=args.sam_checkpoint_path,
            sam_model_type=args.sam_model_type,
        )
        pipe.configure_layout_attention_runtime(
            seam_sync_strength=seam_sync_strength,
        )
        checkpoint_info = _load_outpaint_checkpoint(
            pipe,
            Path(args.checkpoint_path) if args.checkpoint_path else None,
        )
        # CLI explicit override must remain the last authority for inference-time seam sync.
        # Checkpoints may carry a training-time/default value, but smoke/production inference
        # should honor the current run's `--seam_sync_strength`.
        pipe.configure_layout_attention_runtime(
            seam_sync_strength=seam_sync_strength,
        )
        if checkpoint_info is not None and dist_state.is_main_process:
            tqdm.write(
                "[checkpoint] "
                f"path={checkpoint_info['path']} "
                f"format={checkpoint_info['checkpoint_format']} "
                f"mode={checkpoint_info['dit_load_mode']} "
                f"dit_missing={checkpoint_info['dit_missing_keys_count']} "
                f"dit_unexpected={checkpoint_info['dit_unexpected_keys_count']} "
                f"layout_missing={checkpoint_info['layout_missing_keys_count']} "
                f"rre_missing={checkpoint_info['rre_missing_keys_count']}"
            )
        pipe.apply_runtime_geometry(
            target_height=int(args.tile_size[0]),
            target_width=int(args.tile_size[1]),
            num_frames=int(args.num_frames),
            tile_overlap=int(args.overlap),
            relative_position_mode=DEFAULT_OUTPAINT_GEOMETRY.relative_position_mode,
        )
        pipe.condition_builder.tiled = bool(args.vae_tiled)
        pipe.condition_builder.tile_size = tuple(args.vae_tile_size)
        pipe.condition_builder.tile_stride = tuple(args.vae_tile_stride)

        helper = RoundTileInferenceHelperClass(
            tile_height=int(args.tile_size[0]),
            tile_width=int(args.tile_size[1]),
            window_alignment=int(pipe.window_alignment),
            latent_downsample=int(pipe.vae.upsampling_factor),
            default_overlap=int(args.overlap),
        )

        export_canvas_size_hw = parse_hw(args.final_canvas_size)
        required_internal_canvas_hw = derive_internal_canvas_size_hw(
            export_canvas_size_hw,
            crop_rule=DEFAULT_OUTPAINT_GEOMETRY.export_crop,
            alignment=int(pipe.window_alignment),
        )

        if args.canvas_size:
            round_sizes = [parse_hw(value) for value in args.canvas_size]
            if tuple(round_sizes[-1]) != tuple(required_internal_canvas_hw):
                raise ValueError(
                    "The final explicit --canvas_size must match the internal canvas derived from "
                    f"--final_canvas_size={args.final_canvas_size}. Expected {required_internal_canvas_hw}, "
                    f"got {round_sizes[-1]}."
                )
        else:
            round_sizes = compute_round_canvas_sizes_for_export_target(
                (probe.height, probe.width),
                export_canvas_size_hw,
                geometry=DEFAULT_OUTPAINT_GEOMETRY,
                min_overlap=(int(args.overlap), int(args.overlap)),
                window_size=(int(args.tile_size[0]), int(args.tile_size[1])),
            )

        for canvas_h, canvas_w in round_sizes:
            if canvas_h < args.tile_size[0] or canvas_w < args.tile_size[1]:
                raise ValueError(f"Canvas {canvas_h}x{canvas_w} must be >= tile size {tuple(args.tile_size)}")
            if canvas_h % 16 != 0 or canvas_w % 16 != 0:
                raise ValueError("Canvas size must stay 16-pixel aligned.")
        if tuple(round_sizes[-1]) != tuple(required_internal_canvas_hw):
            raise ValueError(
                f"Final internal canvas must be {required_internal_canvas_hw}, got {round_sizes[-1]}."
            )

        if dist_state.is_main_process and args.skip_empty_tiles:
            large_expansion = len(round_sizes) > 1 or (
                round_sizes[-1][0] * round_sizes[-1][1] >= probe.height * probe.width * 2
            )
            if large_expansion:
                tqdm.write(
                    "[warning] skip_empty_tiles=True is a smoke-run optimization only. "
                    "For the canonical 1080p multi-round flow, keeping empty tiles is safer."
                )

        prompt_context = pipe.encode_prompt(args.prompt)
        negative_context = None
        if args.negative_prompt and args.cfg_scale != 1.0:
            negative_context = pipe.encode_prompt(args.negative_prompt)

        current_video: Sequence[Any] | torch.Tensor = decoded.frames
        all_round_meta: List[Dict[str, Any]] = []

        round_progress = tqdm(
            list(enumerate(round_sizes)),
            desc="outpaint-rounds",
            dynamic_ncols=True,
            disable=not dist_state.is_main_process,
        )
        for round_id, (canvas_h, canvas_w) in round_progress:
            current_video, round_meta = run_round(
                pipe,
                helper,
                current_video,
                dist_state=dist_state,
                canvas_height=canvas_h,
                canvas_width=canvas_w,
                prompt_context=prompt_context,
                negative_context=negative_context,
                cfg_scale=float(args.cfg_scale),
                seed=int(args.seed + round_id),
                overlap=int(args.overlap),
                tile_batch_size=int(args.tile_batch_size),
                num_inference_steps=int(args.num_inference_steps),
                sigma_shift=float(args.sigma_shift),
                skip_empty_tiles=bool(args.skip_empty_tiles),
                use_gradient_checkpointing=bool(args.use_gradient_checkpointing),
                use_gradient_checkpointing_offload=bool(args.use_gradient_checkpointing_offload),
                vae_tiled=bool(args.vae_tiled),
                vae_tile_size=tuple(args.vae_tile_size),
                vae_tile_stride=tuple(args.vae_tile_stride),
            )
            round_meta["round_id"] = round_id
            round_meta["canvas_size_hw"] = [canvas_h, canvas_w]
            round_meta["world_size"] = int(dist_state.world_size)
            all_round_meta.append(round_meta)
            round_progress.set_postfix(
                canvas=f"{canvas_h}x{canvas_w}",
                tiles=f"{round_meta['tile_count_used']}/{round_meta['tile_count_total']}",
                world=dist_state.world_size,
            )

            if debug_dir is not None and dist_state.is_main_process:
                round_dir = debug_dir / f"round_{round_id:02d}"
                write_round_debug(round_dir, current_video, round_meta)

        if dist_state.is_main_process:
            if isinstance(current_video, torch.Tensor) or len(current_video) == 0:
                raise TypeError("Final decoded video must be a non-empty PIL frame sequence for export.")
            export_video = crop_video_for_export(
                current_video,
                top=int(DEFAULT_OUTPAINT_GEOMETRY.export_crop.top),
                bottom=int(DEFAULT_OUTPAINT_GEOMETRY.export_crop.bottom),
                left=int(DEFAULT_OUTPAINT_GEOMETRY.export_crop.left),
                right=int(DEFAULT_OUTPAINT_GEOMETRY.export_crop.right),
            )
            saved_width, saved_height = export_video[0].size
            saved_output_size_hw = [int(saved_height), int(saved_width)]
            if tuple(saved_output_size_hw) != tuple(export_canvas_size_hw):
                raise ValueError(
                    f"Export crop produced {saved_output_size_hw}, expected {export_canvas_size_hw}."
                )

            output_fps = float(args.fps) if args.fps is not None else float(probe.fps)
            save_video_ffmpeg(export_video, output_path, fps=output_fps)

            summary_path = output_path.with_suffix(output_path.suffix + ".json")
            write_infer_summary(
                summary_path,
                source_video=Path(args.source_video),
                clip_start=int(decoded.clip_start),
                temporal_plan=decoded.temporal_plan,
                num_frames=int(args.num_frames),
                source_probe=decoded.probe,
                rounds=all_round_meta,
                output_path=output_path,
                output_fps=output_fps,
                world_size=int(dist_state.world_size),
                tile_batch_size=int(args.tile_batch_size),
                skip_empty_tiles=bool(args.skip_empty_tiles),
                internal_canvas_size_hw=[int(required_internal_canvas_hw[0]), int(required_internal_canvas_hw[1])],
                export_size_hw=[int(export_canvas_size_hw[0]), int(export_canvas_size_hw[1])],
                export_crop_rule=DEFAULT_OUTPAINT_GEOMETRY.export_crop.to_dict(),
                saved_output_size_hw=saved_output_size_hw,
                checkpoint_info=checkpoint_info,
            )
    finally:
        cleanup_distributed()
