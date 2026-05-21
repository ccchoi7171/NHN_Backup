#!/usr/bin/env /NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/miniforge3/envs/ucpe/bin/python
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Crop final outpaint video and overlay a red box for the original source region.")
    p.add_argument("--input_video", type=Path, required=True)
    p.add_argument("--summary_json", type=Path, required=True)
    p.add_argument("--output_video", type=Path, required=True)
    p.add_argument("--manual_crop_top", type=int, default=0)
    p.add_argument("--manual_crop_bottom", type=int, default=0)
    p.add_argument("--manual_crop_left", type=int, default=0)
    p.add_argument("--manual_crop_right", type=int, default=0)
    p.add_argument("--box_thickness", type=int, default=4)
    p.add_argument("--inner_top", type=int, default=0)
    p.add_argument("--inner_left", type=int, default=0)
    p.add_argument("--inner_height", type=int, default=None)
    p.add_argument("--inner_width", type=int, default=None)
    p.add_argument("--metadata_out", type=Path, default=None)
    return p.parse_args()


def compute_original_box(summary: dict, crop_top: int, crop_bottom: int, crop_left: int, crop_right: int, inner_top: int, inner_left: int, inner_height: int | None, inner_width: int | None) -> dict:
    rounds = summary["rounds"]
    if not rounds:
        raise ValueError("No rounds found in summary JSON.")

    first_window = rounds[0]["fit_meta"]["placed_window"]
    top = int(first_window["top"])
    left = int(first_window["left"])
    height = int(first_window["height"])
    width = int(first_window["width"])

    for round_meta in rounds[1:]:
        placed = round_meta["fit_meta"]["placed_window"]
        top += int(placed["top"])
        left += int(placed["left"])

    export_crop = summary["export_crop_rule"]
    raw_top = top - int(export_crop["top"]) + int(inner_top)
    raw_left = left - int(export_crop["left"]) + int(inner_left)
    if inner_height is not None:
        height = int(inner_height)
    if inner_width is not None:
        width = int(inner_width)

    raw_h, raw_w = map(int, summary["saved_output_size_hw"])
    final_h = raw_h - int(crop_top) - int(crop_bottom)
    final_w = raw_w - int(crop_left) - int(crop_right)

    final_top = raw_top - int(crop_top)
    final_left = raw_left - int(crop_left)

    if final_top < 0 or final_left < 0:
        raise ValueError(f"Computed box starts outside the final frame: top={final_top}, left={final_left}")
    if final_top + height > final_h or final_left + width > final_w:
        raise ValueError(
            "Computed box exceeds the final frame: "
            f"box={(final_top, final_left, height, width)}, final_hw={(final_h, final_w)}"
        )

    return {
        "raw_output_size_hw": [raw_h, raw_w],
        "final_output_size_hw": [final_h, final_w],
        "raw_box_tlwh": [int(raw_top), int(raw_left), int(height), int(width)],
        "final_box_tlwh": [int(final_top), int(final_left), int(height), int(width)],
        "manual_crop": {
            "top": int(crop_top),
            "bottom": int(crop_bottom),
            "left": int(crop_left),
            "right": int(crop_right),
        },
    }


def run_ffmpeg(input_video: Path, output_video: Path, final_w: int, final_h: int, crop_left: int, crop_top: int, box: dict, thickness: int) -> None:
    top, left, height, width = box["final_box_tlwh"]
    vf = (
        f"crop={final_w}:{final_h}:{int(crop_left)}:{int(crop_top)},"
        f"drawbox=x={int(left)}:y={int(top)}:w={int(width)}:h={int(height)}:color=red@1.0:t={int(thickness)}"
    )
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_video),
        "-vf",
        vf,
        "-an",
        "-vcodec",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(output_video),
    ]
    subprocess.run(cmd, check=True)


def main() -> None:
    args = parse_args()
    summary = json.loads(args.summary_json.read_text(encoding="utf-8"))
    box = compute_original_box(
        summary,
        crop_top=args.manual_crop_top,
        crop_bottom=args.manual_crop_bottom,
        crop_left=args.manual_crop_left,
        crop_right=args.manual_crop_right,
        inner_top=args.inner_top,
        inner_left=args.inner_left,
        inner_height=args.inner_height,
        inner_width=args.inner_width,
    )
    args.output_video.parent.mkdir(parents=True, exist_ok=True)
    run_ffmpeg(
        input_video=args.input_video,
        output_video=args.output_video,
        final_w=int(box["final_output_size_hw"][1]),
        final_h=int(box["final_output_size_hw"][0]),
        crop_left=int(args.manual_crop_left),
        crop_top=int(args.manual_crop_top),
        box=box,
        thickness=int(args.box_thickness),
    )
    metadata_out = args.metadata_out or args.output_video.with_suffix(args.output_video.suffix + ".box.json")
    payload = {
        "input_video": str(args.input_video.resolve()),
        "summary_json": str(args.summary_json.resolve()),
        "output_video": str(args.output_video.resolve()),
        **box,
    }
    metadata_out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
