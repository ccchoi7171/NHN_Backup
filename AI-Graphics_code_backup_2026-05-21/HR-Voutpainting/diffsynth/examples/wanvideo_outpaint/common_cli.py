from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
from typing import Any


def load_geometry_module(diffsynth_root: Path, *, module_name: str = "hrvo_wan_video_outpaint_geometry") -> Any:
    geometry_path = diffsynth_root / "diffsynth" / "pipelines" / "wan_video_outpaint_geometry.py"
    spec = importlib.util.spec_from_file_location(module_name, geometry_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load geometry authority module: {geometry_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def load_geometry_defaults(diffsynth_root: Path) -> tuple[Any, Any]:
    module = load_geometry_module(diffsynth_root)
    return module.DEFAULT_OUTPAINT_GEOMETRY, module.format_hw


def add_sam_layout_arguments(
    parser: argparse.ArgumentParser,
    *,
    default_checkpoint: str | None = None,
    checkpoint_help_suffix: str,
) -> None:
    parser.add_argument(
        "--sam_checkpoint_path",
        type=str,
        default=default_checkpoint,
        help=checkpoint_help_suffix,
    )
    parser.add_argument(
        "--sam_model_type",
        type=str,
        default="vit_b",
        choices=("vit_b", "vit_l", "vit_h"),
        help="segment_anything sam_model_registry key",
    )
