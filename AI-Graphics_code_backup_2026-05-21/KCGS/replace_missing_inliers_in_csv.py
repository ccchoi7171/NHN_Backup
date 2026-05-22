#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path


def parse_args() -> argparse.Namespace:
    root = Path('/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic')
    parser = argparse.ArgumentParser(
        description=(
            'Replace uncacheable inlier rows in the KCGS CSV with newly selected cacheable inlier clips, '
            'preserving total row count and label counts.'
        )
    )
    parser.add_argument(
        '--csv-path',
        type=Path,
        default=root / 'repos/KCGS/random_sampling_ver2_clip_names.csv',
        help='Target CSV to update in place.',
    )
    parser.add_argument(
        '--source-cache-dir',
        type=Path,
        default=root / 'datasets/cache/cache-Wan2.1-T2V-1.3B-resize512-train',
        help='Flat directory of source cache .pth files used to determine cacheable clips.',
    )
    parser.add_argument(
        '--caption-dir',
        type=Path,
        default=root / 'datasets/caption',
        help='Recursive caption root; replacement candidates must have caption txt files.',
    )
    parser.add_argument(
        '--backup-path',
        type=Path,
        default=root / 'repos/KCGS/random_sampling_ver2_clip_names.before_missing_inlier_replacement.csv',
        help='Backup copy path for the original CSV before mutation.',
    )
    parser.add_argument(
        '--mapping-csv',
        type=Path,
        default=root / 'repos/KCGS/dataset/inlier_replacement_mapping.csv',
        help='CSV recording removed inliers and their replacement clip names.',
    )
    parser.add_argument(
        '--summary-json',
        type=Path,
        default=root / 'repos/KCGS/dataset/inlier_replacement_summary.json',
        help='Summary JSON output path.',
    )
    return parser.parse_args()


def atomic_write_text(text: str, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + f'.tmp.{os.getpid()}')
    tmp_path.write_text(text, encoding='utf-8')
    tmp_path.replace(output_path)


def atomic_write_csv(fieldnames: list[str], rows: list[dict[str, str]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + f'.tmp.{os.getpid()}')
    with tmp_path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    tmp_path.replace(output_path)


def atomic_write_json(payload: dict, output_path: Path) -> None:
    atomic_write_text(json.dumps(payload, ensure_ascii=False, indent=2), output_path)


def load_rows(csv_path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with csv_path.open('r', newline='', encoding='utf-8') as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        if fieldnames != ['clip_name', 'inlier/outlier']:
            raise ValueError(f'Unexpected CSV columns in {csv_path}: {fieldnames}')
        return fieldnames, list(reader)


def main() -> None:
    args = parse_args()
    csv_path = args.csv_path.resolve()
    source_cache_dir = args.source_cache_dir.resolve()
    caption_dir = args.caption_dir.resolve()
    backup_path = args.backup_path.resolve()
    mapping_csv = args.mapping_csv.resolve()
    summary_json = args.summary_json.resolve()

    if not csv_path.is_file():
        raise FileNotFoundError(f'CSV not found: {csv_path}')
    if not source_cache_dir.is_dir():
        raise FileNotFoundError(f'Source cache dir not found: {source_cache_dir}')
    if not caption_dir.is_dir():
        raise FileNotFoundError(f'Caption dir not found: {caption_dir}')

    fieldnames, rows = load_rows(csv_path)
    csv_names = [row['clip_name'].strip() for row in rows]
    csv_name_set = set(csv_names)
    if len(csv_name_set) != len(csv_names):
        raise ValueError('CSV already contains duplicate clip_name values; refusing to mutate ambiguously.')

    source_names = {path.stem for path in source_cache_dir.glob('*.pth')}
    caption_names = {path.stem for path in caption_dir.rglob('*.txt')}
    cacheable_names = source_names & caption_names

    missing_row_indices: list[int] = []
    missing_clip_names: list[str] = []
    for idx, row in enumerate(rows):
        clip_name = row['clip_name'].strip()
        label = row['inlier/outlier'].strip().lower()
        if label == 'inlier' and clip_name not in cacheable_names:
            missing_row_indices.append(idx)
            missing_clip_names.append(clip_name)

    original_inliers = sum(row['inlier/outlier'].strip().lower() == 'inlier' for row in rows)
    original_outliers = sum(row['inlier/outlier'].strip().lower() == 'outlier' for row in rows)

    if not missing_row_indices:
        summary = {
            'csv_path': str(csv_path),
            'backup_path': str(backup_path) if backup_path.exists() else None,
            'mapping_csv': str(mapping_csv),
            'summary_json': str(summary_json),
            'rows_total': len(rows),
            'inliers_total': original_inliers,
            'outliers_total': original_outliers,
            'missing_replaced_total': 0,
            'status': 'no_changes_needed',
        }
        atomic_write_json(summary, summary_json)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    replacement_pool = sorted(cacheable_names - csv_name_set)
    if len(replacement_pool) < len(missing_row_indices):
        raise ValueError(
            f'Not enough replacement candidates: need {len(missing_row_indices)}, have {len(replacement_pool)}'
        )
    replacement_clip_names = replacement_pool[: len(missing_row_indices)]

    if not backup_path.exists():
        backup_path.parent.mkdir(parents=True, exist_ok=True)
        backup_path.write_text(csv_path.read_text(encoding='utf-8'), encoding='utf-8')

    mapping_rows: list[dict[str, str]] = []
    for row_index, old_clip, new_clip in zip(missing_row_indices, missing_clip_names, replacement_clip_names):
        rows[row_index]['clip_name'] = new_clip
        rows[row_index]['inlier/outlier'] = 'inlier'
        mapping_rows.append(
            {
                'row_number_1_based_excluding_header': str(row_index + 2),
                'removed_missing_inlier': old_clip,
                'replacement_inlier': new_clip,
            }
        )

    updated_names = [row['clip_name'].strip() for row in rows]
    if len(set(updated_names)) != len(updated_names):
        raise ValueError('Updated CSV would contain duplicate clip_name values.')

    updated_inliers = sum(row['inlier/outlier'].strip().lower() == 'inlier' for row in rows)
    updated_outliers = sum(row['inlier/outlier'].strip().lower() == 'outlier' for row in rows)
    updated_inlier_names = {
        row['clip_name'].strip()
        for row in rows
        if row['clip_name'].strip() and row['inlier/outlier'].strip().lower() == 'inlier'
    }
    residual_uncacheable = sorted(updated_inlier_names - cacheable_names)
    if residual_uncacheable:
        raise ValueError(
            f'Updated CSV still contains uncacheable inliers, first few: {residual_uncacheable[:10]}'
        )

    atomic_write_csv(fieldnames, rows, csv_path)
    atomic_write_csv(
        ['row_number_1_based_excluding_header', 'removed_missing_inlier', 'replacement_inlier'],
        mapping_rows,
        mapping_csv,
    )

    summary = {
        'csv_path': str(csv_path),
        'backup_path': str(backup_path),
        'mapping_csv': str(mapping_csv),
        'rows_total': len(rows),
        'original_inliers_total': original_inliers,
        'original_outliers_total': original_outliers,
        'missing_replaced_total': len(mapping_rows),
        'updated_inliers_total': updated_inliers,
        'updated_outliers_total': updated_outliers,
        'residual_uncacheable_inliers_total': len(residual_uncacheable),
        'replacement_selection_policy': 'lexicographic_first_from_cacheable_pool_not_already_in_csv',
        'first_removed_examples': missing_clip_names[:10],
        'first_replacement_examples': replacement_clip_names[:10],
        'status': 'replaced_missing_inliers',
    }
    atomic_write_json(summary, summary_json)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
