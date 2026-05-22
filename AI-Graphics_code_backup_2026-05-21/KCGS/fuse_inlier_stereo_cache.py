#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Any

import torch


def parse_args() -> argparse.Namespace:
    root = Path('/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic')
    parser = argparse.ArgumentParser(
        description=(
            'Export only inlier clips from the KCGS CSV by fusing cached left/right Wan stereo latents '
            'into a single 1024x512-style latent payload with cached context and caption text.'
        )
    )
    parser.add_argument(
        '--source-cache-dir',
        type=Path,
        default=root / 'datasets/cache/cache-Wan2.1-T2V-1.3B-resize512-train',
        help='Flat directory of source stereo split-cache .pth files.',
    )
    parser.add_argument(
        '--inlier-csv',
        type=Path,
        default=root / 'repos/KCGS/random_sampling_ver2_clip_names.csv',
        help='CSV with clip_name and inlier/outlier columns.',
    )
    parser.add_argument(
        '--caption-dir',
        type=Path,
        default=root / 'datasets/caption',
        help='Recursive caption root containing <clip_name>.txt files across caption subsets.',
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=root / 'repos/KCGS/dataset/cache',
        help='Destination directory for fused cache .pth files.',
    )
    parser.add_argument(
        '--summary-json',
        type=Path,
        default=root / 'repos/KCGS/dataset/cache_export_summary.json',
        help='Summary JSON output path.',
    )
    parser.add_argument(
        '--missing-source-path',
        type=Path,
        default=root / 'repos/KCGS/dataset/cache_missing_source_inliers.txt',
        help='One clip per line for inliers missing from the source cache.',
    )
    parser.add_argument(
        '--missing-caption-path',
        type=Path,
        default=root / 'repos/KCGS/dataset/cache_missing_caption_inliers.txt',
        help='One clip per line for inliers missing caption text files.',
    )
    parser.add_argument(
        '--overwrite',
        action=argparse.BooleanOptionalAction,
        default=False,
        help='Overwrite existing destination .pth files.',
    )
    return parser.parse_args()


def read_inlier_clip_names(csv_path: Path) -> list[str]:
    with csv_path.open('r', newline='', encoding='utf-8') as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames or []
        if 'clip_name' not in columns or 'inlier/outlier' not in columns:
            raise ValueError(f'Unexpected CSV columns: {columns}')
        return [
            row['clip_name'].strip()
            for row in reader
            if row['clip_name'].strip() and row['inlier/outlier'].strip().lower() == 'inlier'
        ]


def build_caption_index(caption_dir: Path) -> dict[str, Path]:
    index: dict[str, Path] = {}
    duplicates: list[str] = []
    for path in sorted(caption_dir.rglob('*.txt')):
        stem = path.stem
        if stem in index and index[stem] != path:
            duplicates.append(stem)
            continue
        index[stem] = path
    if duplicates:
        preview = ', '.join(sorted(set(duplicates))[:10])
        raise ValueError(f'Duplicate caption stems detected under {caption_dir}: {preview}')
    return index


def atomic_torch_save(payload: dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + f'.tmp.{os.getpid()}')
    torch.save(payload, tmp_path)
    tmp_path.replace(output_path)


def atomic_write_lines(lines: list[str], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + f'.tmp.{os.getpid()}')
    with tmp_path.open('w', encoding='utf-8') as handle:
        for line in lines:
            handle.write(f'{line}\n')
    tmp_path.replace(output_path)


def atomic_write_json(payload: dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + f'.tmp.{os.getpid()}')
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp_path.replace(output_path)


def build_output_payload(clip_name: str, source_path: Path, source_payload: dict[str, Any], caption_path: Path, caption: str) -> dict[str, Any]:
    left = source_payload['left_input_latents']
    right = source_payload['right_input_latents']
    context = source_payload['context']
    if not torch.is_tensor(left) or not torch.is_tensor(right) or not torch.is_tensor(context):
        raise TypeError(f'Source payload tensors are malformed for {clip_name}')
    if left.shape != right.shape:
        raise ValueError(f'Left/right latent shape mismatch for {clip_name}: {tuple(left.shape)} vs {tuple(right.shape)}')

    input_latents = torch.cat([left, right], dim=-1).contiguous()
    stereo_strength = source_payload.get('stereo_strength')
    if stereo_strength is None:
        stereo_strength = torch.tensor(0.0, dtype=input_latents.dtype)
    elif torch.is_tensor(stereo_strength):
        stereo_strength = stereo_strength.to(dtype=input_latents.dtype).cpu()
    else:
        stereo_strength = torch.tensor(float(stereo_strength), dtype=input_latents.dtype)

    return {
        'input_latents': input_latents,
        'context': context.contiguous(),
        'caption': caption,
        'caption_path': str(caption_path),
        'video_id': clip_name,
        'clip_name': clip_name,
        'source_cache_path': str(source_path),
        'source_cache_keys': sorted(source_payload.keys()),
        'stereo_strength': stereo_strength,
        'cache_schema': 'wan21_fused_stereo_latent_caption_cache_v1',
        'latent_layout': 'fused_1024x512_from_cached_left_right',
        'latent_num_frames': int(input_latents.shape[1]),
        'source_width': 1024,
        'source_height': 512,
    }


def main() -> None:
    args = parse_args()
    source_cache_dir = args.source_cache_dir.resolve()
    inlier_csv = args.inlier_csv.resolve()
    caption_dir = args.caption_dir.resolve()
    output_dir = args.output_dir.resolve()

    if not source_cache_dir.is_dir():
        raise FileNotFoundError(f'Source cache dir not found: {source_cache_dir}')
    if not inlier_csv.is_file():
        raise FileNotFoundError(f'Inlier CSV not found: {inlier_csv}')
    if not caption_dir.is_dir():
        raise FileNotFoundError(f'Caption dir not found: {caption_dir}')

    inlier_clips = read_inlier_clip_names(inlier_csv)
    caption_index = build_caption_index(caption_dir)
    source_index = {path.stem: path for path in source_cache_dir.glob('*.pth')}

    missing_source: list[str] = []
    missing_caption: list[str] = []
    eligible: list[tuple[str, Path, Path]] = []

    for clip_name in inlier_clips:
        source_path = source_index.get(clip_name)
        if source_path is None:
            missing_source.append(clip_name)
            continue
        caption_path = caption_index.get(clip_name)
        if caption_path is None:
            missing_caption.append(clip_name)
            continue
        eligible.append((clip_name, source_path, caption_path))

    output_dir.mkdir(parents=True, exist_ok=True)

    processed = 0
    skipped_existing = 0
    for idx, (clip_name, source_path, caption_path) in enumerate(eligible, start=1):
        output_path = output_dir / f'{clip_name}.pth'
        if output_path.exists() and not args.overwrite:
            skipped_existing += 1
            if idx % 1000 == 0 or idx == len(eligible):
                print(f'[{idx}/{len(eligible)}] skipped_existing={skipped_existing} processed={processed}')
            continue

        source_payload = torch.load(source_path, map_location='cpu')
        required = {'left_input_latents', 'right_input_latents', 'context'}
        missing = sorted(required - set(source_payload.keys()))
        if missing:
            raise KeyError(f'{source_path} missing required keys: {missing}')
        caption = caption_path.read_text(encoding='utf-8').strip()
        if not caption:
            raise ValueError(f'Empty caption text for {clip_name}: {caption_path}')

        payload = build_output_payload(clip_name, source_path, source_payload, caption_path, caption)
        atomic_torch_save(payload, output_path)
        processed += 1

        if idx % 1000 == 0 or idx == len(eligible):
            print(f'[{idx}/{len(eligible)}] processed={processed} skipped_existing={skipped_existing}')

    summary = {
        'source_cache_dir': str(source_cache_dir),
        'inlier_csv': str(inlier_csv),
        'caption_dir': str(caption_dir),
        'output_dir': str(output_dir),
        'inlier_total': len(inlier_clips),
        'source_cache_total': len(source_index),
        'caption_index_total': len(caption_index),
        'eligible_total': len(eligible),
        'processed': processed,
        'skipped_existing': skipped_existing,
        'missing_source_total': len(missing_source),
        'missing_caption_total': len(missing_caption),
        'overwrite': bool(args.overwrite),
    }
    atomic_write_json(summary, args.summary_json.resolve())
    atomic_write_lines(missing_source, args.missing_source_path.resolve())
    atomic_write_lines(missing_caption, args.missing_caption_path.resolve())
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
