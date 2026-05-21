#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import random
import shutil
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import zipfile

try:
    from tqdm.auto import tqdm
except ImportError:
    class tqdm:  # type: ignore[override]
        def __init__(self, iterable=None, total=None, initial=0, **kwargs):
            self.iterable = iterable

        def __iter__(self):
            if self.iterable is None:
                return iter(())
            return iter(self.iterable)

        def update(self, n=1):
            return None

        def close(self):
            return None

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            self.close()
            return False

HF_DATASET_URL = "https://huggingface.co/datasets/nkp37/OpenVid-1M"
HF_METADATA_CSV_URL = f"{HF_DATASET_URL}/resolve/main/data/train/OpenVidHD.csv"
HF_METADATA_JSON_URL = f"{HF_DATASET_URL}/resolve/main/OpenVidHD/OpenVidHD.json"
HF_OPENVIDHD_BASE_URL = f"{HF_DATASET_URL}/resolve/main/OpenVidHD"
GITHUB_REFERENCE_URL = "https://github.com/NJU-PCALab/OpenVid-1M"
GITHUB_DOWNLOAD_SCRIPT_URL = (
    "https://github.com/NJU-PCALab/OpenVid-1M/blob/main/download_scripts/download_OpenVid.py"
)

DEFAULT_DISTRIBUTION_PARTS = [1, 6, 11, 16, 21, 27, 32, 37, 42, 47, 52, 57, 62, 67, 72, 78, 83, 88, 93, 98]
FIRST_21_PARTS = list(range(1, 22))
TOTAL_LOGICAL_PARTS = 98
TRAIN_RATIO = 0.96
VALIDATION_RATIO = 0.02
TEST_RATIO = 0.02
SPLIT_SEED = 42
TRAIN_FOLDER_SIZE = 1000
MANIFEST_HEADER = ["video_path", "caption"]
COLLISION_SUFFIX_TEMPLATE = "__p{part:03d}__s{split}__d{ordinal:03d}"
TEMP_JOIN_MARKER = "__tmp_joined__"
TEMP_SCRATCH_MARKER = "__tmp__"
DOWNLOAD_CHUNK_SIZE = 1024 * 1024


@dataclass(frozen=True)
class Paths:
    root: Path
    output: Path
    official: Path
    metadata: Path
    mapping: Path
    zips: Path
    extracted: Path
    manifests: Path
    logs: Path
    tmp: Path
    upstream_verification: Path


@dataclass
class SampleRecord:
    video_name: str
    caption: str
    part: int
    source_row_order: int
    json_index: int
    split: Optional[str] = None
    resolved_stem: Optional[str] = None
    destination_video: Optional[Path] = None
    destination_text: Optional[Path] = None

    @property
    def basename(self) -> str:
        return Path(self.video_name).stem


class StageError(RuntimeError):
    pass


class RunLoggerAdapter(logging.LoggerAdapter):
    def process(self, msg, kwargs):
        return msg, kwargs


class OpenVidPipeline:
    def __init__(self, args: argparse.Namespace) -> None:
        root = Path(args.root).expanduser().resolve()
        output = Path(args.output).expanduser().resolve()
        self.args = args
        self.paths = Paths(
            root=root,
            output=output,
            official=root / "official",
            metadata=root / "metadata",
            mapping=root / "mapping",
            zips=root / "zips" / "openvidhd_selected",
            extracted=root / "extracted" / "openvidhd_selected",
            manifests=root / "manifests",
            logs=root / "logs",
            tmp=root / ".tmp",
            upstream_verification=root / "manifests" / "upstream_structure_verification.json",
        )
        self.selected_parts = self._resolve_parts()
        self.logger = self._setup_logging()
        self.summary: Dict[str, object] = {
            "selected_parts": self.selected_parts,
            "dry_run": args.dry_run,
            "stages": [],
            "skips": defaultdict(int),
        }
        self.metadata_csv_path = self.paths.metadata / "OpenVidHD.csv"
        self.metadata_json_path = self.paths.metadata / "OpenVidHD.json"

    def _setup_logging(self) -> RunLoggerAdapter:
        timestamp = utc_now_compact()
        self.paths.logs.mkdir(parents=True, exist_ok=True)
        log_path = self.paths.logs / f"openvidhd_{timestamp}.log"
        logger = logging.getLogger(f"openvidhd.{timestamp}")
        logger.setLevel(logging.INFO)
        logger.handlers.clear()
        formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        logger.addHandler(stream_handler)
        logger.propagate = False
        return RunLoggerAdapter(logger, {"log_path": str(log_path)})

    def _resolve_parts(self) -> List[int]:
        if self.args.parts:
            selected = parse_parts_csv(self.args.parts)
        else:
            subset = self.args.subset or "distribution_1tb"
            if subset == "distribution_1tb":
                selected = list(DEFAULT_DISTRIBUTION_PARTS)
            elif subset == "first_21_parts":
                selected = list(FIRST_21_PARTS)
            else:
                raise StageError(
                    f"Unsupported subset '{subset}'. Expected distribution_1tb, first_21_parts, or --parts."
                )
        if self.args.max_parts is not None:
            if self.args.max_parts < 1:
                raise StageError("--max-parts must be >= 1 when provided.")
            selected = selected[: self.args.max_parts]
        return selected

    def ensure_layout(self) -> None:
        for path in (
            self.paths.root,
            self.paths.official,
            self.paths.metadata,
            self.paths.mapping,
            self.paths.zips,
            self.paths.extracted,
            self.paths.manifests,
            self.paths.logs,
            self.paths.tmp,
            self.paths.output,
            self.paths.output / "train",
            self.paths.output / "validation",
            self.paths.output / "test",
        ):
            path.mkdir(parents=True, exist_ok=True)

    def run(self) -> int:
        self.ensure_layout()
        self.log_plan_summary()

        metadata_state = None
        needs_metadata = any(
            [
                self.args.download_metadata,
                self.args.prepare_dataset,
                self.args.extract,
                self.args.download_parts,
            ]
        )
        if needs_metadata:
            metadata_state = self.download_and_load_metadata()
            self.write_upstream_verification(metadata_state)

        if self.args.download_parts:
            self.download_parts()
        elif self.args.dry_run:
            self.logger.info("No heavy archive download will start unless non-dry-run includes --download-parts.")

        if self.args.extract:
            self.extract_selected_parts()

        if self.args.prepare_dataset:
            if metadata_state is None:
                raise StageError("Dataset preparation requires metadata; run with --download-metadata or another metadata-using stage.")
            self.prepare_dataset(metadata_state)

        if self.args.cleanup_temp:
            self.cleanup_temp()

        self.write_run_summary()
        self.print_manual_commands()
        return 0

    def log_plan_summary(self) -> None:
        subset_name = self.args.subset or "distribution_1tb"
        self.logger.info("OpenVidHD pipeline start")
        self.logger.info("root=%s", self.paths.root)
        self.logger.info("output=%s", self.paths.output)
        self.logger.info("subset=%s parts=%s", subset_name, ",".join(map(str, self.selected_parts)))
        self.logger.info(
            "flags download_metadata=%s download_parts=%s extract=%s prepare_dataset=%s dry_run=%s overwrite=%s max_videos=%s max_parts=%s cleanup_temp=%s",
            self.args.download_metadata,
            self.args.download_parts,
            self.args.extract,
            self.args.prepare_dataset,
            self.args.dry_run,
            self.args.overwrite,
            self.args.max_videos,
            self.args.max_parts,
            self.args.cleanup_temp,
        )

    def download_and_load_metadata(self) -> Dict[str, object]:
        self.logger.info("Stage: metadata")
        self.summary["stages"].append("metadata")
        self._download_small_file(HF_METADATA_CSV_URL, self.metadata_csv_path)
        self._download_small_file(HF_METADATA_JSON_URL, self.metadata_json_path)
        csv_rows = load_csv_rows(self.metadata_csv_path)
        routing = load_json_routing(self.metadata_json_path)
        joined, skipped = build_join_records(csv_rows, routing)
        self.write_mapping_artifacts(joined, skipped)
        state = {
            "csv_rows": csv_rows,
            "routing": routing,
            "joined": joined,
            "skipped": skipped,
            "official_split_detected": False,
            "split_strategy_used": "deterministic_96_2_2_seed_42",
        }
        self.logger.info(
            "metadata loaded: csv_rows=%d routed_records=%d json_only_unmatched=%d csv_only_unmatched=%d duplicate_csv_names=%d",
            len(csv_rows),
            len(joined),
            len(skipped["json_only_unmatched"]),
            len(skipped["csv_only_unmatched"]),
            len(skipped["duplicate_csv_entries"]),
        )
        return state

    def write_mapping_artifacts(self, joined: List[SampleRecord], skipped: Dict[str, list]) -> None:
        joined_csv = self.paths.mapping / "openvidhd_joined.csv"
        skipped_json = self.paths.mapping / "openvidhd_skips.json"
        with joined_csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["video", "caption", "part", "source_row_order", "json_index"])
            for record in joined:
                writer.writerow([record.video_name, record.caption, record.part, record.source_row_order, record.json_index])
        with skipped_json.open("w", encoding="utf-8") as handle:
            json.dump(skipped, handle, indent=2, ensure_ascii=False)

    def write_upstream_verification(self, metadata_state: Dict[str, object]) -> None:
        skipped = metadata_state["skipped"]
        artifact = {
            "source_urls": [HF_DATASET_URL, HF_METADATA_CSV_URL, HF_METADATA_JSON_URL, GITHUB_REFERENCE_URL, GITHUB_DOWNLOAD_SCRIPT_URL],
            "metadata_files": {
                "csv": str(self.metadata_csv_path),
                "json": str(self.metadata_json_path),
            },
            "part_naming": {
                "1_14": "OpenVidHD_part_<n>.zip",
                "15_98": "OpenVidHD_part_<n>_part_aa/_part_ab",
            },
            "logical_parts_count": TOTAL_LOGICAL_PARTS,
            "join_authority": {
                "caption_authority": "OpenVidHD.csv",
                "archive_routing_authority": "OpenVidHD.json",
            },
            "json_csv_mismatch_count": len(skipped["json_only_unmatched"]),
            "mismatch_policy": "skip/log or quarantine unmatched, missing-caption, broken, unsupported, and non-mp4 items; never silently pair",
            "official_split_detected": metadata_state["official_split_detected"],
            "split_strategy_used": metadata_state["split_strategy_used"],
            "generated_at": utc_now_iso(),
        }
        with self.paths.upstream_verification.open("w", encoding="utf-8") as handle:
            json.dump(artifact, handle, indent=2, ensure_ascii=False)
        self.logger.info("wrote upstream verification artifact: %s", self.paths.upstream_verification)

    def download_parts(self) -> None:
        self.logger.info("Stage: download-parts")
        self.summary["stages"].append("download-parts")
        part_progress = tqdm(self.selected_parts, total=len(self.selected_parts), desc="download logical parts", unit="part")
        for part in part_progress:
            for filename in archive_filenames_for_part(part):
                url = f"{HF_OPENVIDHD_BASE_URL}/{filename}"
                target = self.paths.zips / filename
                if self.args.dry_run:
                    self.logger.info("DRY-RUN download plan: %s -> %s", url, target)
                    continue
                self._download_large_file(url, target)

    def extract_selected_parts(self) -> None:
        self.logger.info("Stage: extract")
        self.summary["stages"].append("extract")
        part_progress = tqdm(self.selected_parts, total=len(self.selected_parts), desc="extract logical parts", unit="part")
        for part in part_progress:
            dest_dir = self.paths.extracted / f"part_{part:03d}"
            if self.args.dry_run:
                self.logger.info("DRY-RUN extract plan: part=%03d -> %s", part, dest_dir)
                continue
            dest_dir.mkdir(parents=True, exist_ok=True)
            archive_path, temporary_archive = self._materialize_archive_for_part(part)
            try:
                flatten_extract_zip(archive_path, dest_dir, overwrite=self.args.overwrite, logger=self.logger)
            finally:
                if temporary_archive and temporary_archive.exists():
                    temporary_archive.unlink()
            self.logger.info("extracted part %03d to %s", part, dest_dir)

    def prepare_dataset(self, metadata_state: Dict[str, object]) -> None:
        self.logger.info("Stage: prepare-dataset")
        self.summary["stages"].append("prepare-dataset")
        joined: List[SampleRecord] = metadata_state["joined"]
        selected = [record for record in joined if record.part in set(self.selected_parts)]
        if self.args.max_videos is not None:
            if self.args.max_videos < 1:
                raise StageError("--max-videos must be >= 1 when provided.")
            selected = selected[: self.args.max_videos]
        self.logger.info("selected joined records for dataset prep: %d", len(selected))
        assigned = assign_splits(selected)
        apply_collision_suffixes(assigned)

        manifests: Dict[str, List[Tuple[str, str]]] = {"train": [], "validation": [], "test": []}
        per_split_index = {"train": 0, "validation": 0, "test": 0}
        skip_records: List[Dict[str, object]] = []
        dry_run_preview_limit = 10
        record_progress = tqdm(assigned, total=len(assigned), desc="prepare dataset pairs", unit="pair")
        for record in record_progress:
            split_dir = self.resolve_split_dir(record.split or "train", per_split_index[record.split or "train"])
            video_dest = split_dir / f"{record.resolved_stem}.mp4"
            text_dest = split_dir / f"{record.resolved_stem}.txt"
            if self.args.dry_run:
                planned_source = self.paths.extracted / f"part_{record.part:03d}" / record.video_name
                if sum(len(rows) for rows in manifests.values()) < dry_run_preview_limit:
                    self.logger.info("DRY-RUN prepare preview: %s -> %s", planned_source, video_dest)
                per_split_index[record.split or "train"] += 1
                manifests[record.split or "train"].append((str(video_dest.resolve()), record.caption))
                continue

            source = self.find_extracted_source(record)
            if source is None:
                entry = skip_entry(record, "missing_extracted_source", detail="expected extracted source video is absent")
                skip_records.append(entry)
                self.increment_skip("missing_extracted_source")
                self.logger.warning("skip missing extracted source: %s", record.video_name)
                continue
            if source.suffix.lower() != ".mp4":
                entry = skip_entry(record, "non_mp4", detail=str(source))
                skip_records.append(entry)
                self.increment_skip("non_mp4")
                self.logger.warning("skip non-mp4 source: %s", source)
                continue
            if not ffprobe_ok(source):
                entry = skip_entry(record, "broken_video", detail=str(source))
                skip_records.append(entry)
                self.increment_skip("broken_video")
                self.logger.warning("skip broken video: %s", source)
                continue

            split_dir.mkdir(parents=True, exist_ok=True)
            write_caption_file(text_dest, record.caption, overwrite=self.args.overwrite)
            link_or_copy_file(source, video_dest, overwrite=self.args.overwrite)
            record.destination_video = video_dest
            record.destination_text = text_dest
            per_split_index[record.split or "train"] += 1
            manifests[record.split or "train"].append((str(video_dest.resolve()), record.caption))

        self.write_dataset_manifests(manifests)
        self.write_prepare_logs(skip_records, manifests)
        self.logger.info(
            "dataset preparation complete: train=%d validation=%d test=%d skipped=%d",
            len(manifests["train"]),
            len(manifests["validation"]),
            len(manifests["test"]),
            len(skip_records),
        )

    def write_dataset_manifests(self, manifests: Dict[str, List[Tuple[str, str]]]) -> None:
        for split, rows in manifests.items():
            manifest_path = self.paths.output / f"{split}.csv"
            if self.args.dry_run:
                self.logger.info("DRY-RUN manifest plan: %s rows=%d", manifest_path, len(rows))
                continue
            with manifest_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(MANIFEST_HEADER)
                for row in tqdm(rows, total=len(rows), desc=f"write {split} manifest", unit="row"):
                    writer.writerow(row)

    def write_prepare_logs(self, skip_records: List[Dict[str, object]], manifests: Dict[str, List[Tuple[str, str]]]) -> None:
        summary_path = self.paths.logs / "prepare_dataset_summary.json"
        payload = {
            "generated_at": utc_now_iso(),
            "dry_run": self.args.dry_run,
            "output": str(self.paths.output),
            "counts": {split: len(rows) for split, rows in manifests.items()},
            "skips": skip_records,
        }
        with summary_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)

    def find_extracted_source(self, record: SampleRecord) -> Optional[Path]:
        candidates = [
            self.paths.extracted / f"part_{record.part:03d}" / record.video_name,
            self.paths.extracted / f"part_{record.part:03d}" / Path(record.video_name).name,
        ]
        for candidate in candidates:
            if candidate.exists():
                return candidate
        return None

    def resolve_split_dir(self, split: str, split_index: int) -> Path:
        if split == "train":
            bucket = (split_index // TRAIN_FOLDER_SIZE) + 1
            return self.paths.output / "train" / f"{bucket:03d}"
        return self.paths.output / split

    def _materialize_archive_for_part(self, part: int) -> Tuple[Path, Optional[Path]]:
        filenames = archive_filenames_for_part(part)
        if len(filenames) == 1:
            archive_path = self.paths.zips / filenames[0]
            if not archive_path.exists():
                raise StageError(f"Archive missing for part {part}: {archive_path}")
            return archive_path, None
        joined_path = self.paths.zips / f"OpenVidHD_part_{part}{TEMP_JOIN_MARKER}.zip"
        if joined_path.exists() and not self.args.overwrite:
            return joined_path, joined_path
        with joined_path.open("wb") as outfile:
            for filename in filenames:
                piece = self.paths.zips / filename
                if not piece.exists():
                    raise StageError(f"Split archive segment missing for part {part}: {piece}")
                with piece.open("rb") as infile:
                    shutil.copyfileobj(infile, outfile)
        return joined_path, joined_path

    def _download_small_file(self, url: str, destination: Path) -> None:
        self._download(url, destination, allow_in_dry_run=True)

    def _download_large_file(self, url: str, destination: Path) -> None:
        self._download(url, destination, allow_in_dry_run=False)

    def _download(self, url: str, destination: Path, allow_in_dry_run: bool) -> None:
        if destination.exists() and not self.args.overwrite:
            self.logger.info("reuse existing file: %s", destination)
            return
        if self.args.dry_run and not allow_in_dry_run:
            self.logger.info("DRY-RUN skip download: %s", url)
            return
        destination.parent.mkdir(parents=True, exist_ok=True)
        suffix = ".part" if not allow_in_dry_run else ".tmp"
        tmp_path = self.paths.tmp / f"{destination.name}{suffix}"
        if self.args.overwrite and tmp_path.exists():
            tmp_path.unlink()
        try:
            self.logger.info("download %s -> %s", url, destination)
            self._stream_download(url, tmp_path, allow_resume=not allow_in_dry_run, destination_name=destination.name)
            tmp_path.replace(destination)
        except (HTTPError, URLError) as exc:
            raise StageError(f"Failed to download {url}: {exc}") from exc
        finally:
            if tmp_path.exists() and allow_in_dry_run:
                tmp_path.unlink()

    def _stream_download(self, url: str, tmp_path: Path, allow_resume: bool, destination_name: str) -> None:
        tmp_path.parent.mkdir(parents=True, exist_ok=True)
        attempted_resume = allow_resume and tmp_path.exists() and tmp_path.stat().st_size > 0
        while True:
            offset = tmp_path.stat().st_size if attempted_resume and tmp_path.exists() else 0
            headers = {"Range": f"bytes={offset}-"} if offset > 0 else {}
            request = Request(url, headers=headers)
            with urlopen(request) as response:
                status = getattr(response, "status", response.getcode())
                if offset > 0 and status != 206:
                    self.logger.info("resume unsupported or reset for %s; restarting download", destination_name)
                    tmp_path.unlink(missing_ok=True)
                    attempted_resume = False
                    continue
                total = content_length_total(response, offset)
                mode = "ab" if offset > 0 else "wb"
                with tmp_path.open(mode) as handle, tqdm(
                    total=total,
                    initial=offset,
                    desc=f"download {destination_name}",
                    unit="B",
                    unit_scale=True,
                ) as progress:
                    while True:
                        chunk = response.read(DOWNLOAD_CHUNK_SIZE)
                        if not chunk:
                            break
                        handle.write(chunk)
                        progress.update(len(chunk))
            return

    def cleanup_temp(self) -> None:
        self.logger.info("Stage: cleanup-temp")
        self.summary["stages"].append("cleanup-temp")
        removed: List[str] = []
        for child in self.paths.tmp.glob("*"):
            remove_path(child)
            removed.append(str(child))
        for path in self.paths.zips.glob(f"*{TEMP_JOIN_MARKER}*"):
            remove_path(path)
            removed.append(str(path))
        for path in self.paths.extracted.rglob(f"*{TEMP_SCRATCH_MARKER}*"):
            remove_path(path)
            removed.append(str(path))
        cleanup_log = self.paths.logs / "cleanup_temp.json"
        with cleanup_log.open("w", encoding="utf-8") as handle:
            json.dump({"generated_at": utc_now_iso(), "removed": removed}, handle, indent=2)
        self.logger.info("cleanup-temp removed %d path(s)", len(removed))

    def write_run_summary(self) -> None:
        summary_path = self.paths.logs / "run_summary.json"
        payload = {
            "generated_at": utc_now_iso(),
            "dry_run": self.args.dry_run,
            "selected_parts": self.selected_parts,
            "stages": self.summary["stages"],
            "skips": dict(self.summary["skips"]),
        }
        with summary_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)

    def print_manual_commands(self) -> None:
        root = str(self.paths.root)
        output = str(self.paths.output)
        distribution_cmd = (
            f"python {self.paths.root / 'openVid_dataset_download.py'} --root {root} --output {output} "
            "--subset distribution_1tb --download-metadata --download-parts --extract --prepare-dataset"
        )
        first21_cmd = (
            f"python {self.paths.root / 'openVid_dataset_download.py'} --root {root} --output {output} "
            "--subset first_21_parts --download-metadata --download-parts --extract --prepare-dataset"
        )
        self.logger.info("manual heavy-stage command (distribution_1tb): %s", distribution_cmd)
        self.logger.info("manual heavy-stage command (first_21_parts): %s", first21_cmd)

    def increment_skip(self, key: str) -> None:
        skips = self.summary["skips"]
        assert isinstance(skips, defaultdict)
        skips[key] += 1


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare an OpenVidHD download/extract/dataset-packing pipeline with safe dry-run behavior, "
            "CSV-caption authority, JSON archive-routing authority, deterministic 96/2/2 splitting, "
            "and no automatic heavy download unless a non-dry-run command explicitly includes --download-parts."
        )
    )
    parser.add_argument("--root", required=True, help="Pipeline workspace root, e.g. OpenVid-1M")
    parser.add_argument("--output", required=True, help="Final dataset output root")
    parser.add_argument(
        "--subset",
        default="distribution_1tb",
        choices=["distribution_1tb", "first_21_parts"],
        help="Subset preset; overridden by --parts when provided",
    )
    parser.add_argument("--parts", help="Explicit CSV list of logical part numbers, e.g. 1,6,11")
    parser.add_argument("--download-metadata", action="store_true", help="Fetch/refresh OpenVidHD.csv and OpenVidHD.json")
    parser.add_argument("--download-parts", action="store_true", help="Download selected archive parts; heavy stage only on non-dry-run")
    parser.add_argument("--extract", action="store_true", help="Extract selected parts into extracted/openvidhd_selected")
    parser.add_argument("--prepare-dataset", action="store_true", help="Create dataset train/validation/test outputs and manifests")
    parser.add_argument("--dry-run", action="store_true", help="Plan and verify without starting any heavy archive downloads or dataset mutations")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing metadata, archives, extracted files, or dataset outputs")
    parser.add_argument("--max-videos", type=int, help="Cap prepared joined records after part filtering for bounded validation")
    parser.add_argument("--max-parts", type=int, help="Cap selected logical parts after subset resolution for bounded validation")
    parser.add_argument("--cleanup-temp", action="store_true", help="Delete temp/staging artifacts while preserving metadata, mapping, manifests, logs, and final outputs")
    return parser.parse_args(argv)


def parse_parts_csv(value: str) -> List[int]:
    seen = set()
    parts: List[int] = []
    for token in value.split(","):
        token = token.strip()
        if not token:
            continue
        try:
            part = int(token)
        except ValueError as exc:
            raise StageError(f"Invalid part token '{token}' in --parts") from exc
        if not 1 <= part <= TOTAL_LOGICAL_PARTS:
            raise StageError(f"Part {part} out of range; expected 1..{TOTAL_LOGICAL_PARTS}")
        if part not in seen:
            seen.add(part)
            parts.append(part)
    if not parts:
        raise StageError("--parts did not contain any valid logical part numbers")
    return parts


def load_csv_rows(path: Path) -> List[Dict[str, object]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise StageError(f"CSV metadata missing header: {path}")
        required = {"video", "caption"}
        if not required.issubset({name.strip() for name in reader.fieldnames}):
            raise StageError(f"CSV metadata missing required columns {required}: {reader.fieldnames}")
        rows: List[Dict[str, object]] = []
        for row_index, row in enumerate(reader):
            rows.append(
                {
                    "video": (row.get("video") or "").strip(),
                    "caption": (row.get("caption") or "").strip(),
                    "row_index": row_index,
                    "raw": row,
                }
            )
        return rows


def load_json_routing(path: Path) -> Dict[int, List[str]]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    parts: Dict[int, List[str]] = {}
    items: Iterable[object]
    if isinstance(payload, list):
        items = payload
    else:
        items = [payload]
    for item in items:
        if not isinstance(item, dict):
            raise StageError("Unexpected OpenVidHD.json structure; expected dict entries keyed by partN")
        for key, values in item.items():
            if not key.startswith("part"):
                continue
            try:
                part_number = int(key.replace("part", ""))
            except ValueError as exc:
                raise StageError(f"Unexpected part key in JSON routing: {key}") from exc
            if not isinstance(values, list):
                raise StageError(f"Unexpected JSON routing payload for {key}; expected list")
            parts[part_number] = [str(value).strip() for value in values if str(value).strip()]
    if len(parts) != TOTAL_LOGICAL_PARTS:
        raise StageError(f"Expected {TOTAL_LOGICAL_PARTS} logical parts in OpenVidHD.json, found {len(parts)}")
    return parts


def build_join_records(
    csv_rows: List[Dict[str, object]],
    routing: Dict[int, List[str]],
) -> Tuple[List[SampleRecord], Dict[str, list]]:
    csv_by_video: Dict[str, Dict[str, object]] = {}
    duplicate_csv_entries: List[Dict[str, object]] = []
    missing_caption_rows: List[Dict[str, object]] = []
    for row in csv_rows:
        video = str(row["video"])
        caption = str(row["caption"])
        if not video:
            continue
        if not caption:
            missing_caption_rows.append({"video": video, "row_index": row["row_index"]})
            continue
        if video in csv_by_video:
            duplicate_csv_entries.append({"video": video, "kept_row_index": csv_by_video[video]["row_index"], "ignored_row_index": row["row_index"]})
            continue
        csv_by_video[video] = row

    joined: List[SampleRecord] = []
    json_only_unmatched: List[Dict[str, object]] = []
    matched_video_names = set()
    json_global_index = 0
    for part in range(1, TOTAL_LOGICAL_PARTS + 1):
        for video_name in routing.get(part, []):
            row = csv_by_video.get(video_name)
            if row is None:
                json_only_unmatched.append({"video": video_name, "part": part, "json_index": json_global_index})
                json_global_index += 1
                continue
            matched_video_names.add(video_name)
            joined.append(
                SampleRecord(
                    video_name=video_name,
                    caption=str(row["caption"]),
                    part=part,
                    source_row_order=int(row["row_index"]),
                    json_index=json_global_index,
                )
            )
            json_global_index += 1
    csv_only_unmatched = [
        {"video": video_name, "row_index": row["row_index"]}
        for video_name, row in csv_by_video.items()
        if video_name not in matched_video_names
    ]
    return joined, {
        "json_only_unmatched": json_only_unmatched,
        "csv_only_unmatched": csv_only_unmatched,
        "missing_caption_rows": missing_caption_rows,
        "duplicate_csv_entries": duplicate_csv_entries,
    }


def assign_splits(records: List[SampleRecord]) -> List[SampleRecord]:
    ordered = list(records)
    rng = random.Random(SPLIT_SEED)
    rng.shuffle(ordered)
    total = len(ordered)
    train_count = math.floor(total * TRAIN_RATIO)
    validation_count = math.floor(total * VALIDATION_RATIO)
    test_count = total - train_count - validation_count
    for index, record in enumerate(ordered):
        if index < train_count:
            record.split = "train"
        elif index < train_count + validation_count:
            record.split = "validation"
        else:
            record.split = "test"
    assert sum(1 for r in ordered if r.split == "train") == train_count
    assert sum(1 for r in ordered if r.split == "validation") == validation_count
    assert sum(1 for r in ordered if r.split == "test") == test_count
    return ordered


def apply_collision_suffixes(records: List[SampleRecord]) -> None:
    per_split: Dict[str, Dict[str, List[SampleRecord]]] = defaultdict(lambda: defaultdict(list))
    for record in records:
        assert record.split is not None
        per_split[record.split][record.basename].append(record)
    for split, grouped in per_split.items():
        for basename, colliders in grouped.items():
            ordered = sorted(colliders, key=lambda r: (r.basename, r.part, r.source_row_order))
            if len(ordered) == 1:
                ordered[0].resolved_stem = basename
                continue
            for ordinal, record in enumerate(ordered):
                suffix = COLLISION_SUFFIX_TEMPLATE.format(part=record.part, split=split, ordinal=ordinal)
                record.resolved_stem = f"{basename}{suffix}"


def flatten_extract_zip(archive_path: Path, dest_dir: Path, overwrite: bool, logger: logging.LoggerAdapter) -> None:
    with zipfile.ZipFile(archive_path) as zf:
        members = [member for member in zf.infolist() if not member.is_dir()]
        for member in tqdm(members, total=len(members), desc=f"extract {archive_path.name}", unit="file"):
            if member.is_dir():
                continue
            target = dest_dir / Path(member.filename).name
            if target.exists() and not overwrite:
                logger.info("reuse extracted file: %s", target)
                continue
            with zf.open(member) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)


def archive_filenames_for_part(part: int) -> List[str]:
    if not 1 <= part <= TOTAL_LOGICAL_PARTS:
        raise StageError(f"Part {part} out of range; expected 1..{TOTAL_LOGICAL_PARTS}")
    if part <= 14:
        return [f"OpenVidHD_part_{part}.zip"]
    return [f"OpenVidHD_part_{part}_part_aa", f"OpenVidHD_part_{part}_part_ab"]


def content_length_total(response, offset: int) -> Optional[int]:
    header = response.headers.get("Content-Length")
    if not header:
        return None
    try:
        length = int(header)
    except ValueError:
        return None
    return length + offset if offset > 0 else length


def ffprobe_ok(path: Path) -> bool:
    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_name",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        return True
    return result.returncode == 0 and bool(result.stdout.strip())


def write_caption_file(path: Path, caption: str, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        return
    path.write_text(caption + "\n", encoding="utf-8")


def link_or_copy_file(source: Path, destination: Path, overwrite: bool) -> None:
    if destination.exists():
        if not overwrite:
            return
        destination.unlink()
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def skip_entry(record: SampleRecord, reason: str, detail: str) -> Dict[str, object]:
    return {
        "video": record.video_name,
        "part": record.part,
        "split": record.split,
        "reason": reason,
        "detail": detail,
    }


def remove_path(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    elif path.exists() or path.is_symlink():
        path.unlink()


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def utc_now_compact() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    try:
        pipeline = OpenVidPipeline(args)
        return pipeline.run()
    except StageError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
