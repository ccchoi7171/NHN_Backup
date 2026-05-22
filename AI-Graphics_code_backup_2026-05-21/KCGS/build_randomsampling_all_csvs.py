from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def parse_args() -> argparse.Namespace:
    repo = Path(__file__).resolve().parent
    dataset = repo / "dataset"
    parser = argparse.ArgumentParser(
        description=(
            "Build training-friendly CSVs with resolved/predicted cache .pth paths for "
            "random_sampling_ver2.csv and random_sampling_ver3.csv."
        )
    )
    parser.add_argument("--repo-root", type=Path, default=repo)
    parser.add_argument("--ver2-csv", type=Path, default=repo / "random_sampling_ver2.csv")
    parser.add_argument("--ver3-csv", type=Path, default=repo / "random_sampling_ver3.csv")
    parser.add_argument("--cache-dir", type=Path, default=dataset / "cache")
    parser.add_argument("--cache2-dir", type=Path, default=dataset / "cache2")
    parser.add_argument("--outlier-cache-dir", type=Path, default=dataset / "outlier_cache")
    parser.add_argument("--outlier-cache2-dir", type=Path, default=dataset / "outlier_cache2")
    parser.add_argument("--cache2-alpha-csv", type=Path, default=dataset / "cache2_alpha_clip_names.csv")
    parser.add_argument("--ver3-output", type=Path, default=repo / "randomsampling_all.csv")
    parser.add_argument("--ver2-output", type=Path, default=repo / "randomsampling_all_abal.csv")
    parser.add_argument("--summary-json", type=Path, default=repo / "randomsampling_all_summary.json")
    return parser.parse_args()


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_clip_names(path: Path) -> set[str]:
    if not path.exists():
        return set()
    rows = read_csv_rows(path)
    names: set[str] = set()
    for row in rows:
        clip_name = (row.get("clip_name") or "").strip()
        if clip_name:
            names.add(clip_name)
    return names


def build_cache_index(cache_dirs: dict[str, Path]) -> dict[str, tuple[str, Path]]:
    index: dict[str, tuple[str, Path]] = {}
    duplicates: list[tuple[str, str, str]] = []
    for cache_name, cache_dir in cache_dirs.items():
        for path in cache_dir.glob("*.pth"):
            clip_name = path.stem
            previous = index.get(clip_name)
            if previous is not None:
                duplicates.append((clip_name, previous[0], cache_name))
                continue
            index[clip_name] = (cache_name, path)
    if duplicates:
        preview = ", ".join(f"{clip}:{a}/{b}" for clip, a, b in duplicates[:10])
        raise RuntimeError(f"Duplicate clip_name across cache dirs: {preview}")
    return index


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def infer_cache_dir_for_ver2(
    clip_name: str,
    label: str,
    alpha_clip_names: set[str],
    cache_dirs: dict[str, Path],
) -> tuple[str, str]:
    label = label.strip().lower()
    if label == "outlier":
        return "outlier_cache", "predicted_from_ver2_label_outlier"
    if clip_name in alpha_clip_names:
        return "cache2", "predicted_from_cache2_alpha"
    return "cache", "predicted_from_ver2_label_inlier"


def infer_cache_dir_for_ver3(
    clip_name: str,
    clip_path: str,
    alpha_clip_names: set[str],
    cache_dirs: dict[str, Path],
) -> tuple[str, str]:
    clip_path = clip_path.strip()
    if "/outlier2/Clip/" in clip_path:
        return "outlier_cache2", "predicted_from_ver3_clip_path_outlier2"
    if "/outlier/Clip/" in clip_path:
        return "outlier_cache", "predicted_from_ver3_clip_path_outlier"
    if clip_name in alpha_clip_names:
        return "cache2", "predicted_from_cache2_alpha"
    return "cache", "predicted_from_ver3_clip_path_inlier"


def resolve_existing_path(clip_name: str, allowed_cache_sources: list[str], cache_dirs: dict[str, Path]) -> tuple[str, Path] | None:
    for cache_source in allowed_cache_sources:
        cache_path = cache_dirs[cache_source] / f"{clip_name}.pth"
        if cache_path.exists():
            return cache_source, cache_path
    return None


def build_ver2_rows(
    rows: list[dict[str, str]],
    alpha_clip_names: set[str],
    cache_dirs: dict[str, Path],
) -> tuple[list[dict[str, str]], dict[str, int]]:
    output_rows: list[dict[str, str]] = []
    source_counter: Counter[str] = Counter()
    for row in rows:
        clip_name = (row.get("clip_name") or "").strip()
        label = (row.get("inlier/outlier") or "").strip()
        predicted_cache_source, predicted_mode = infer_cache_dir_for_ver2(clip_name, label, alpha_clip_names, cache_dirs)
        allowed_cache_sources = [predicted_cache_source]
        if predicted_cache_source == "cache":
            allowed_cache_sources = ["cache", "cache2"]
        existing = resolve_existing_path(clip_name, allowed_cache_sources, cache_dirs)
        if existing is not None:
            cache_source, cache_path = existing
            cache_exists_now = "true"
            resolve_mode = "actual_existing_cache"
        else:
            cache_source, resolve_mode = predicted_cache_source, predicted_mode
            cache_path = cache_dirs[cache_source] / f"{clip_name}.pth"
            cache_exists_now = "false"
        source_counter[f"{cache_source}:{cache_exists_now}"] += 1
        output_rows.append(
            {
                "clip_name": clip_name,
                "inlier/outlier": label,
                "cache_path": str(cache_path),
                "cache_source": cache_source,
                "cache_exists_now": cache_exists_now,
                "cache_resolve_mode": resolve_mode,
            }
        )
    return output_rows, dict(source_counter)


def build_ver3_rows(
    rows: list[dict[str, str]],
    alpha_clip_names: set[str],
    cache_dirs: dict[str, Path],
) -> tuple[list[dict[str, str]], dict[str, int]]:
    output_rows: list[dict[str, str]] = []
    source_counter: Counter[str] = Counter()
    for row in rows:
        clip_path = (row.get("Clip_path") or "").strip()
        caption_path = (row.get("Caption_path") or "").strip()
        label = (row.get("inlier/outlier") or "").strip()
        clip_name = Path(clip_path).stem
        predicted_cache_source, predicted_mode = infer_cache_dir_for_ver3(clip_name, clip_path, alpha_clip_names, cache_dirs)
        allowed_cache_sources = [predicted_cache_source]
        existing = resolve_existing_path(clip_name, allowed_cache_sources, cache_dirs)
        if existing is not None:
            cache_source, cache_path = existing
            cache_exists_now = "true"
            resolve_mode = "actual_existing_cache"
        else:
            cache_source, resolve_mode = predicted_cache_source, predicted_mode
            cache_path = cache_dirs[cache_source] / f"{clip_name}.pth"
            cache_exists_now = "false"
        source_counter[f"{cache_source}:{cache_exists_now}"] += 1
        output_rows.append(
            {
                "Clip_path": clip_path,
                "Caption_path": caption_path,
                "clip_name": clip_name,
                "inlier/outlier": label,
                "cache_path": str(cache_path),
                "cache_source": cache_source,
                "cache_exists_now": cache_exists_now,
                "cache_resolve_mode": resolve_mode,
            }
        )
    return output_rows, dict(source_counter)


def write_rows(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    ensure_parent(path)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    cache_dirs = {
        "cache": args.cache_dir.resolve(),
        "cache2": args.cache2_dir.resolve(),
        "outlier_cache": args.outlier_cache_dir.resolve(),
        "outlier_cache2": args.outlier_cache2_dir.resolve(),
    }
    cache_index = build_cache_index(cache_dirs)
    alpha_clip_names = read_clip_names(args.cache2_alpha_csv.resolve())

    ver2_rows = read_csv_rows(args.ver2_csv.resolve())
    ver3_rows = read_csv_rows(args.ver3_csv.resolve())

    ver2_output_rows, ver2_counts = build_ver2_rows(ver2_rows, alpha_clip_names, cache_dirs)
    ver3_output_rows, ver3_counts = build_ver3_rows(ver3_rows, alpha_clip_names, cache_dirs)

    write_rows(
        args.ver2_output.resolve(),
        ["clip_name", "inlier/outlier", "cache_path", "cache_source", "cache_exists_now", "cache_resolve_mode"],
        ver2_output_rows,
    )
    write_rows(
        args.ver3_output.resolve(),
        ["Clip_path", "Caption_path", "clip_name", "inlier/outlier", "cache_path", "cache_source", "cache_exists_now", "cache_resolve_mode"],
        ver3_output_rows,
    )

    summary = {
        "ver2_input_rows": len(ver2_rows),
        "ver3_input_rows": len(ver3_rows),
        "cache_index_total": len(cache_index),
        "alpha_clip_name_total": len(alpha_clip_names),
        "ver2_output_path": str(args.ver2_output.resolve()),
        "ver3_output_path": str(args.ver3_output.resolve()),
        "ver2_cache_resolution_counts": ver2_counts,
        "ver3_cache_resolution_counts": ver3_counts,
    }
    ensure_parent(args.summary_json.resolve())
    args.summary_json.resolve().write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
