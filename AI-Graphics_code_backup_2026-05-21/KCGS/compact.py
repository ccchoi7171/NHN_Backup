#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover - fallback for minimal envs
    class tqdm:  # type: ignore[override]
        def __init__(self, *args: Any, total: int | None = None, desc: str | None = None, **_: Any) -> None:
            self.total = total
            self.desc = desc or "progress"
            self.count = 0

        def update(self, n: int = 1) -> None:
            self.count += n
            total = "?" if self.total is None else str(self.total)
            print(f"[{self.desc}] {self.count}/{total}", flush=True)

        def set_postfix(self, *args: Any, **kwargs: Any) -> None:
            return None

        def close(self) -> None:
            return None

        @staticmethod
        def write(message: str) -> None:
            print(message, flush=True)


@dataclass(frozen=True)
class FileTask:
    input_path: str
    output_path: str
    in_place: bool
    overwrite: bool
    dry_run: bool
    verify: bool
    skip_already_compact: bool


@dataclass
class TensorAudit:
    tensor_count: int = 0
    tensor_bytes: int = 0
    storage_bytes_sum: int = 0
    oversized_storage_tensors: int = 0
    nonzero_offset_tensors: int = 0
    noncontiguous_tensors: int = 0

    def merge(self, other: "TensorAudit") -> "TensorAudit":
        self.tensor_count += other.tensor_count
        self.tensor_bytes += other.tensor_bytes
        self.storage_bytes_sum += other.storage_bytes_sum
        self.oversized_storage_tensors += other.oversized_storage_tensors
        self.nonzero_offset_tensors += other.nonzero_offset_tensors
        self.noncontiguous_tensors += other.noncontiguous_tensors
        return self

    @property
    def needs_compaction(self) -> bool:
        return (
            self.oversized_storage_tensors > 0
            or self.nonzero_offset_tensors > 0
            or self.noncontiguous_tensors > 0
        )


@dataclass
class FileResult:
    status: str
    input_path: str
    output_path: str
    input_size: int = 0
    output_size: int = 0
    saved_bytes: int = 0
    tensor_count: int = 0
    tensor_bytes: int = 0
    storage_bytes_before: int = 0
    storage_bytes_after: int = 0
    oversized_storage_tensors_before: int = 0
    nonzero_offset_tensors_before: int = 0
    noncontiguous_tensors_before: int = 0
    error: str | None = None


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description=(
            "Compact existing KCGS outlier cache .pth files by re-saving tensors into fresh storage. "
            "This is CPU/I/O bound: it does not re-encode videos or use GPU inference."
        )
    )
    parser.add_argument("--input-dir", type=Path, default=repo_root / "dataset/outlier_cache")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output root. Defaults to in-place compaction inside --input-dir.",
    )
    parser.add_argument("--pattern", type=str, default="*.pth")
    parser.add_argument("--recursive", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--min-input-size-mib", type=float, default=0.0)
    parser.add_argument(
        "--sort",
        type=str,
        default="size-desc",
        choices=("name", "size-desc", "size-asc"),
        help="Process largest files first by default so in-place compaction frees space sooner.",
    )
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--sample-offset", type=int, default=0)
    parser.add_argument("--max-files", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--torch-num-threads", type=int, default=1)
    parser.add_argument("--overwrite", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--skip-already-compact", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--verify", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--dry-run", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--summary-json", type=Path, default=None)
    parser.add_argument("--failure-json", type=Path, default=None)
    parser.add_argument("--progress-desc", type=str, default=None)
    return parser.parse_args()


def _atomic_write_json(payload: Any, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + f".tmp.{os.getpid()}")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_path.replace(output_path)


def _tensor_nbytes(tensor: torch.Tensor) -> int:
    return int(tensor.element_size() * tensor.numel())


def _storage_nbytes(tensor: torch.Tensor) -> int:
    storage = tensor.untyped_storage() if hasattr(tensor, "untyped_storage") else tensor.storage()
    return int(storage.nbytes())


def _audit_object(obj: Any) -> TensorAudit:
    audit = TensorAudit()
    if torch.is_tensor(obj):
        tensor_bytes = _tensor_nbytes(obj)
        storage_bytes = _storage_nbytes(obj)
        storage_offset = int(obj.storage_offset()) if hasattr(obj, "storage_offset") else 0
        audit.tensor_count = 1
        audit.tensor_bytes = tensor_bytes
        audit.storage_bytes_sum = storage_bytes
        audit.oversized_storage_tensors = int(storage_bytes != tensor_bytes)
        audit.nonzero_offset_tensors = int(storage_offset != 0)
        audit.noncontiguous_tensors = int(not obj.is_contiguous())
        return audit
    if isinstance(obj, dict):
        for value in obj.values():
            audit.merge(_audit_object(value))
        return audit
    if isinstance(obj, list):
        for value in obj:
            audit.merge(_audit_object(value))
        return audit
    if isinstance(obj, tuple):
        for value in obj:
            audit.merge(_audit_object(value))
        return audit
    return audit


def _compact_object(obj: Any) -> Any:
    if torch.is_tensor(obj):
        return obj.detach().contiguous().clone()
    if isinstance(obj, dict):
        return obj.__class__((key, _compact_object(value)) for key, value in obj.items())
    if isinstance(obj, list):
        return [_compact_object(value) for value in obj]
    if isinstance(obj, tuple):
        if hasattr(obj, "_fields"):
            return obj.__class__(*(_compact_object(value) for value in obj))
        return tuple(_compact_object(value) for value in obj)
    return obj


def _assert_equivalent(left: Any, right: Any, *, path: str = "root") -> None:
    if torch.is_tensor(left):
        if not torch.is_tensor(right):
            raise ValueError(f"{path}: expected tensor, got {type(right).__name__}")
        if left.shape != right.shape:
            raise ValueError(f"{path}: shape mismatch {tuple(left.shape)} != {tuple(right.shape)}")
        if left.dtype != right.dtype:
            raise ValueError(f"{path}: dtype mismatch {left.dtype} != {right.dtype}")
        if not torch.equal(left, right):
            raise ValueError(f"{path}: tensor values differ after compaction")
        return
    if isinstance(left, dict):
        if not isinstance(right, dict):
            raise ValueError(f"{path}: expected dict, got {type(right).__name__}")
        if list(left.keys()) != list(right.keys()):
            raise ValueError(f"{path}: dict keys differ")
        for key in left:
            _assert_equivalent(left[key], right[key], path=f"{path}.{key}")
        return
    if isinstance(left, list):
        if not isinstance(right, list):
            raise ValueError(f"{path}: expected list, got {type(right).__name__}")
        if len(left) != len(right):
            raise ValueError(f"{path}: list length differs")
        for idx, (left_item, right_item) in enumerate(zip(left, right)):
            _assert_equivalent(left_item, right_item, path=f"{path}[{idx}]")
        return
    if isinstance(left, tuple):
        if not isinstance(right, tuple):
            raise ValueError(f"{path}: expected tuple, got {type(right).__name__}")
        if len(left) != len(right):
            raise ValueError(f"{path}: tuple length differs")
        for idx, (left_item, right_item) in enumerate(zip(left, right)):
            _assert_equivalent(left_item, right_item, path=f"{path}[{idx}]")
        return
    if left != right:
        raise ValueError(f"{path}: value differs {left!r} != {right!r}")


def _atomic_torch_save(payload: Any, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(output_path.name + f".tmp.{os.getpid()}")
    try:
        torch.save(payload, tmp_path)
        tmp_path.replace(output_path)
    finally:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except FileNotFoundError:
            pass


def _worker_init(torch_num_threads: int) -> None:
    torch.set_grad_enabled(False)
    threads = max(1, int(torch_num_threads))
    try:
        torch.set_num_threads(threads)
    except Exception:
        pass
    try:
        torch.set_num_interop_threads(1)
    except Exception:
        pass


def _process_file(task: FileTask) -> FileResult:
    input_path = Path(task.input_path)
    output_path = Path(task.output_path)
    input_size = int(input_path.stat().st_size)

    try:
        if (not task.in_place) and output_path.exists() and (not task.overwrite):
            return FileResult(
                status="skipped_existing",
                input_path=str(input_path),
                output_path=str(output_path),
                input_size=input_size,
            )

        payload = torch.load(input_path, map_location="cpu", weights_only=False)
        before_audit = _audit_object(payload)
        if task.in_place and task.skip_already_compact and not before_audit.needs_compaction:
            return FileResult(
                status="skipped_already_compact",
                input_path=str(input_path),
                output_path=str(output_path),
                input_size=input_size,
                output_size=input_size,
                tensor_count=before_audit.tensor_count,
                tensor_bytes=before_audit.tensor_bytes,
                storage_bytes_before=before_audit.storage_bytes_sum,
                storage_bytes_after=before_audit.storage_bytes_sum,
                oversized_storage_tensors_before=before_audit.oversized_storage_tensors,
                nonzero_offset_tensors_before=before_audit.nonzero_offset_tensors,
                noncontiguous_tensors_before=before_audit.noncontiguous_tensors,
            )

        compacted = _compact_object(payload)
        after_audit = _audit_object(compacted)
        if after_audit.needs_compaction:
            raise RuntimeError(
                "Compaction output still has shared/offset/noncontiguous tensor storage "
                f"(oversized={after_audit.oversized_storage_tensors}, "
                f"offset={after_audit.nonzero_offset_tensors}, "
                f"noncontiguous={after_audit.noncontiguous_tensors})"
            )

        if task.dry_run:
            return FileResult(
                status="would_process",
                input_path=str(input_path),
                output_path=str(output_path),
                input_size=input_size,
                tensor_count=before_audit.tensor_count,
                tensor_bytes=before_audit.tensor_bytes,
                storage_bytes_before=before_audit.storage_bytes_sum,
                storage_bytes_after=after_audit.storage_bytes_sum,
                oversized_storage_tensors_before=before_audit.oversized_storage_tensors,
                nonzero_offset_tensors_before=before_audit.nonzero_offset_tensors,
                noncontiguous_tensors_before=before_audit.noncontiguous_tensors,
            )

        _atomic_torch_save(compacted, output_path)
        output_size = int(output_path.stat().st_size)

        if task.verify:
            reloaded = torch.load(output_path, map_location="cpu", weights_only=False)
            _assert_equivalent(payload, reloaded)
            verify_audit = _audit_object(reloaded)
            if verify_audit.needs_compaction:
                raise RuntimeError(
                    "Reloaded compact file still has oversized/offset/noncontiguous tensors "
                    f"(oversized={verify_audit.oversized_storage_tensors}, "
                    f"offset={verify_audit.nonzero_offset_tensors}, "
                    f"noncontiguous={verify_audit.noncontiguous_tensors})"
                )
            del reloaded

        result = FileResult(
            status="processed",
            input_path=str(input_path),
            output_path=str(output_path),
            input_size=input_size,
            output_size=output_size,
            saved_bytes=max(0, input_size - output_size),
            tensor_count=before_audit.tensor_count,
            tensor_bytes=before_audit.tensor_bytes,
            storage_bytes_before=before_audit.storage_bytes_sum,
            storage_bytes_after=after_audit.storage_bytes_sum,
            oversized_storage_tensors_before=before_audit.oversized_storage_tensors,
            nonzero_offset_tensors_before=before_audit.nonzero_offset_tensors,
            noncontiguous_tensors_before=before_audit.noncontiguous_tensors,
        )
        del payload
        del compacted
        gc.collect()
        return result
    except Exception as exc:
        return FileResult(
            status="failed",
            input_path=str(input_path),
            output_path=str(output_path),
            input_size=input_size,
            error=str(exc),
        )


def _list_files(input_dir: Path, *, pattern: str, recursive: bool) -> list[Path]:
    iterator = input_dir.rglob(pattern) if recursive else input_dir.glob(pattern)
    return [path.resolve() for path in iterator if path.is_file()]


def _sort_files(paths: list[Path], mode: str) -> list[Path]:
    if mode == "name":
        return sorted(paths, key=lambda path: str(path))
    if mode == "size-asc":
        return sorted(paths, key=lambda path: (path.stat().st_size, str(path)))
    if mode == "size-desc":
        return sorted(paths, key=lambda path: (-path.stat().st_size, str(path)))
    raise ValueError(f"Unsupported sort mode: {mode}")


def _apply_selection(
    paths: list[Path],
    *,
    min_input_size_mib: float,
    shard_index: int,
    num_shards: int,
    sample_offset: int,
    max_files: int | None,
) -> list[Path]:
    if num_shards <= 0:
        raise ValueError(f"num_shards must be positive, got {num_shards}")
    if not (0 <= shard_index < num_shards):
        raise ValueError(f"shard_index must be in [0, {num_shards - 1}], got {shard_index}")
    if sample_offset < 0:
        raise ValueError(f"sample_offset must be non-negative, got {sample_offset}")
    if max_files is not None and max_files < 0:
        raise ValueError(f"max_files must be non-negative, got {max_files}")

    min_size_bytes = int(float(min_input_size_mib) * 1024 * 1024)
    if min_size_bytes > 0:
        paths = [path for path in paths if path.stat().st_size >= min_size_bytes]
    paths = [path for idx, path in enumerate(paths) if idx % num_shards == shard_index]
    paths = paths[sample_offset:]
    if max_files is not None:
        paths = paths[:max_files]
    return paths


def _build_tasks(
    paths: list[Path],
    *,
    input_dir: Path,
    output_dir: Path,
    overwrite: bool,
    dry_run: bool,
    verify: bool,
    skip_already_compact: bool,
) -> list[FileTask]:
    in_place = input_dir == output_dir
    tasks: list[FileTask] = []
    for path in paths:
        rel_path = path.relative_to(input_dir)
        output_path = (output_dir / rel_path).resolve()
        tasks.append(
            FileTask(
                input_path=str(path),
                output_path=str(output_path),
                in_place=in_place,
                overwrite=overwrite,
                dry_run=dry_run,
                verify=verify,
                skip_already_compact=skip_already_compact,
            )
        )
    return tasks


def _human_bytes(num_bytes: int) -> str:
    units = ["B", "KiB", "MiB", "GiB", "TiB"]
    value = float(num_bytes)
    for unit in units:
        if abs(value) < 1024.0 or unit == units[-1]:
            return f"{value:.2f}{unit}"
        value /= 1024.0
    return f"{num_bytes}B"


def _run_tasks(tasks: list[FileTask], *, num_workers: int, torch_num_threads: int, progress_desc: str) -> tuple[list[FileResult], float]:
    start_time = time.time()
    results: list[FileResult] = []
    progress = tqdm(total=len(tasks), desc=progress_desc, unit="file", dynamic_ncols=True, smoothing=0.05)

    processed = 0
    skipped = 0
    failed = 0
    saved_bytes = 0

    def handle_result(result: FileResult) -> None:
        nonlocal processed, skipped, failed, saved_bytes
        results.append(result)
        if result.status == "processed":
            processed += 1
            saved_bytes += result.saved_bytes
        elif result.status.startswith("skipped") or result.status == "would_process":
            skipped += 1
        elif result.status == "failed":
            failed += 1
        progress.update(1)
        progress.set_postfix(
            processed=processed,
            skipped=skipped,
            failed=failed,
            saved=_human_bytes(saved_bytes),
            refresh=False,
        )

    if num_workers <= 1:
        _worker_init(torch_num_threads)
        for task in tasks:
            handle_result(_process_file(task))
        progress.close()
        return results, time.time() - start_time

    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=num_workers,
        mp_context=ctx,
        initializer=_worker_init,
        initargs=(torch_num_threads,),
    ) as executor:
        future_map = {executor.submit(_process_file, task): task for task in tasks}
        for future in as_completed(future_map):
            handle_result(future.result())
    progress.close()
    return results, time.time() - start_time


def main() -> None:
    args = parse_args()
    input_dir = args.input_dir.resolve()
    output_dir = (args.output_dir.resolve() if args.output_dir is not None else input_dir)

    if not input_dir.exists():
        raise FileNotFoundError(f"Input dir does not exist: {input_dir}")
    if args.num_workers <= 0:
        raise ValueError(f"num_workers must be positive, got {args.num_workers}")
    if args.torch_num_threads <= 0:
        raise ValueError(f"torch_num_threads must be positive, got {args.torch_num_threads}")

    paths = _list_files(input_dir, pattern=args.pattern, recursive=args.recursive)
    paths = _sort_files(paths, args.sort)
    paths = _apply_selection(
        paths,
        min_input_size_mib=args.min_input_size_mib,
        shard_index=args.shard_index,
        num_shards=args.num_shards,
        sample_offset=args.sample_offset,
        max_files=args.max_files,
    )
    tasks = _build_tasks(
        paths,
        input_dir=input_dir,
        output_dir=output_dir,
        overwrite=args.overwrite,
        dry_run=args.dry_run,
        verify=args.verify,
        skip_already_compact=args.skip_already_compact,
    )

    total_input_bytes = sum(Path(task.input_path).stat().st_size for task in tasks)
    progress_desc = args.progress_desc or f"compact[{args.shard_index}/{args.num_shards}]"
    start_payload = {
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "in_place": bool(input_dir == output_dir),
        "selected_files": len(tasks),
        "total_input_bytes": total_input_bytes,
        "total_input_human": _human_bytes(total_input_bytes),
        "num_workers": args.num_workers,
        "torch_num_threads": args.torch_num_threads,
        "verify": bool(args.verify),
        "dry_run": bool(args.dry_run),
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
        "sort": args.sort,
        "min_input_size_mib": args.min_input_size_mib,
    }
    print(json.dumps(start_payload, ensure_ascii=False), flush=True)
    if not tasks:
        return

    results, elapsed = _run_tasks(
        tasks,
        num_workers=args.num_workers,
        torch_num_threads=args.torch_num_threads,
        progress_desc=progress_desc,
    )

    failures = [asdict(result) for result in results if result.status == "failed"]
    processed = [result for result in results if result.status == "processed"]
    skipped_existing = sum(1 for result in results if result.status == "skipped_existing")
    skipped_already_compact = sum(1 for result in results if result.status == "skipped_already_compact")
    would_process = sum(1 for result in results if result.status == "would_process")
    total_output_bytes = sum(result.output_size for result in processed)
    total_saved_bytes = sum(result.saved_bytes for result in processed)
    oversized_before = sum(result.oversized_storage_tensors_before for result in processed)
    summary = {
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "in_place": bool(input_dir == output_dir),
        "selected_files": len(tasks),
        "processed": len(processed),
        "skipped_existing": skipped_existing,
        "skipped_already_compact": skipped_already_compact,
        "would_process": would_process,
        "failed": len(failures),
        "num_workers": args.num_workers,
        "torch_num_threads": args.torch_num_threads,
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
        "elapsed_sec": round(elapsed, 3),
        "rate_files_per_sec": round(len(results) / max(elapsed, 1e-9), 6),
        "total_input_bytes": total_input_bytes,
        "total_output_bytes": total_output_bytes,
        "total_saved_bytes": total_saved_bytes,
        "total_saved_human": _human_bytes(total_saved_bytes),
        "oversized_storage_tensors_before": oversized_before,
    }
    if args.summary_json is not None:
        _atomic_write_json(summary, args.summary_json.resolve())
    if args.failure_json is not None:
        _atomic_write_json(failures, args.failure_json.resolve())
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)

    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
