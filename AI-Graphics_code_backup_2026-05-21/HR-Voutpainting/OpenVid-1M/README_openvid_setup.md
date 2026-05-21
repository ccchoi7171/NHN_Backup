# OpenVidHD dataset pipeline operator README

This document is the operator guide for the approved OpenVidHD dataset pipeline rooted at:

- Pipeline root: `/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/OpenVid-1M`
- Final dataset root: `/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/dataset`
- Tiny-test dataset root: `/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/dataset_test_openvid`
- CLI contract path: `/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/OpenVid-1M/openVid_dataset_download.py`


## Heavy-download safety boundary

The full OpenVidHD heavy download is **not auto-started** by the approved implementation contract.

Only **operator-invoked, non-dry-run commands that include `--download-parts`** are allowed to fetch heavy dataset parts.

That means:

- metadata-only commands do **not** fetch heavy parts
- dry-run commands do **not** fetch heavy parts
- planning and verification flows do **not** auto-start the ~1TB heavy stage
- the manual heavy stage begins only when you run a non-dry-run command with `--download-parts`

## Environment setup

Create and use the `openVid` conda environment:

```bash
conda create -n openVid python=3.11 -y
conda activate openVid
python -m pip install --upgrade pip tqdm
```

The current pipeline implementation uses the Python standard library plus `tqdm` for progress bars.

If `conda activate openVid` does not put the environment interpreter first on this server, use the explicit fallback:

```bash
/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/miniforge3/envs/openVid/bin/python
```

## tmux workflow

Create a persistent tmux session for long-running work:

```bash
tmux new -s openVid
```

Reattach later with:

```bash
tmux attach -t openVid
```

## Internal layout under `OpenVid-1M`

The approved internal layout is:

```text
/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/OpenVid-1M/
  official/
  metadata/
  mapping/
  zips/openvidhd_selected/
  extracted/openvidhd_selected/
  manifests/
  logs/
  .tmp/
  openVid_dataset_download.py
```

Directory roles:

- `official/` — pinned upstream reference repo and source material
- `metadata/` — authoritative metadata files such as `OpenVidHD.csv` and `OpenVidHD.json`
- `mapping/` — normalized joins, split tables, skip indexes, and quarantine records
- `zips/openvidhd_selected/` — selected archive parts and joined split archives
- `extracted/openvidhd_selected/` — extracted raw video payloads before dataset packing
- `manifests/` — upstream verification artifact and pipeline-owned metadata manifests
- `logs/` — run logs, skip logs, cleanup logs, and summaries
- `.tmp/` — temporary staging and transient scratch data

## Output layout under `dataset`

The final dataset contract is:

```text
/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/dataset/
  train/
    001/
      <resolved_name>.mp4
      <resolved_name>.txt
    ...
  validation/
    <resolved_name>.mp4
    <resolved_name>.txt
  test/
    <resolved_name>.mp4
    <resolved_name>.txt
  train.csv
  validation.csv
  test.csv
```

Output rules:

- `train/<NNN>/` rolls over every 1000 training pairs
- `validation/` and `test/` are flat
- every kept sample has matching `.mp4` and `.txt`
- every manifest uses the exact header `video_path,caption`
- every manifest row uses an **absolute** video path

The tiny-test output root at `/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/dataset_test_openvid` mirrors the same layout.

## CLI flags and subset contract

The approved CLI contract is a single script with these required flags:

- `--root`
- `--output`
- `--subset`
- `--parts`
- `--download-metadata`
- `--download-parts`
- `--extract`
- `--prepare-dataset`
- `--dry-run`
- `--overwrite`
- `--max-videos`
- `--max-parts`
- `--cleanup-temp`

Supported subset selection:

- default preset: `--subset distribution_1tb`
- optional preset: `--subset first_21_parts`
- custom explicit part list: `--parts 1,6,11,...`

The distribution-preserving preset is fixed to these logical parts:

```text
1,6,11,16,21,27,32,37,42,47,52,57,62,67,72,78,83,88,93,98
```

## Exact operator commands

### 1) Metadata-only verification

This safely verifies metadata handling and writes `upstream_structure_verification.json` without starting any heavy part download:

```bash
python /NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/OpenVid-1M/openVid_dataset_download.py --root /NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/OpenVid-1M --output /NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/dataset --download-metadata
```

### 2) Dry-run planning command

This prints the full pipeline plan for the distribution-preserving subset without downloading heavy parts:

```bash
python /NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/OpenVid-1M/openVid_dataset_download.py --root /NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/OpenVid-1M --output /NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/dataset --subset distribution_1tb --download-metadata --download-parts --extract --prepare-dataset --dry-run
```

### 3) Tiny-test command

This is the bounded verification path. It uses the dedicated test output root, limits work to `--max-videos 10`, and caps parts with `--max-parts 1`:

```bash
python /NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/OpenVid-1M/openVid_dataset_download.py --root /NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/OpenVid-1M --output /NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/dataset_test_openvid --subset distribution_1tb --download-metadata --download-parts --extract --prepare-dataset --max-videos 10 --max-parts 1 --cleanup-temp
```

### 4) Full distribution-preserving manual command

Run this only when you intentionally want the heavy stage:

```bash
python /NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/OpenVid-1M/openVid_dataset_download.py --root /NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/OpenVid-1M --output /NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/dataset --subset distribution_1tb --download-metadata --download-parts --extract --prepare-dataset
```

### 5) Optional `first_21_parts` manual command

Use this only when you explicitly want the contiguous first 21 parts:

```bash
python /NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/OpenVid-1M/openVid_dataset_download.py --root /NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/OpenVid-1M --output /NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/dataset --subset first_21_parts --download-metadata --download-parts --extract --prepare-dataset
```

## Metadata authority and routing rules

The approved data authority contract is:

- `OpenVidHD.csv` is the **caption authority**
- `OpenVidHD.json` is the **archive-routing authority**

Archive naming rules:

- parts `1..14` use single archives named `OpenVidHD_part_<n>.zip`
- parts `15..98` use split archives named `OpenVidHD_part_<n>_part_aa` and `OpenVidHD_part_<n>_part_ab`

If a filename appears in JSON but not in the CSV caption source, it must be skipped and logged or quarantined. It must never be silently paired.

## Resume behavior

The approved pipeline contract requires safe reruns and resumable behavior.

Operator expectation:

- rerunning the same command should reuse already-complete work when possible
- completed downloads, extracted artifacts, and packed samples should be skipped cleanly instead of duplicated
- logs should make resume decisions obvious
- the same tiny-test command can be rerun to confirm resumability

Recommended rerun check:

```bash
python /NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/OpenVid-1M/openVid_dataset_download.py --root /NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/OpenVid-1M --output /NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/dataset_test_openvid --subset distribution_1tb --download-metadata --download-parts --extract --prepare-dataset --max-videos 10 --max-parts 1 --cleanup-temp
```

## `--cleanup-temp` behavior

`--cleanup-temp` is allowed to remove only temporary or staging artifacts under:

- `/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/OpenVid-1M/.tmp/`
- temporary files in `/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/OpenVid-1M/zips/openvidhd_selected/`
- temporary scratch directories in `/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/OpenVid-1M/extracted/openvidhd_selected/`
`--cleanup-temp` must preserve:

- `/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/OpenVid-1M/metadata/`
- `/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/OpenVid-1M/mapping/`
- `/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/OpenVid-1M/manifests/`
- `/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/OpenVid-1M/logs/`
- `/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/dataset/`
- `/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/dataset_test_openvid/`
- `/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/OpenVid-1M/manifests/upstream_structure_verification.json`
- retained logs, manifests, and verification evidence

If you want to remove the tiny-test dataset after inspection, do it manually after verification:

```bash
rm -rf /NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/dataset_test_openvid
```

## Logs and verification artifact

Expected operator-visible artifacts:

- logs directory: `/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/OpenVid-1M/logs/`
- manifests directory: `/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/OpenVid-1M/manifests/`
- upstream verification artifact: `/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/OpenVid-1M/manifests/upstream_structure_verification.json`

The verification artifact must record:

- `source_urls`
- `metadata_files`
- `part_naming`
- `logical_parts_count`
- `join_authority`
- `json_csv_mismatch_count`
- `mismatch_policy`
- `official_split_detected`
- `split_strategy_used`
- `generated_at`

## High-resolution validity check with `ffprobe`

OpenVidHD membership is the HD preference source, and the approved pipeline must not re-encode or downsample by default.

Spot-check a produced sample with `ffprobe`:

```bash
ffprobe /NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/dataset_test_openvid/train/001/<resolved_name>.mp4
```

Useful things to confirm from the probe output:

- the file is a readable MP4
- the stream metadata is intact
- no unexpected re-encode or downsample step was introduced by the pipeline

## Quick operator checklist

1. Activate `openVid`.
2. Start or attach tmux with `tmux attach -t openVid`.
3. Run metadata-only verification first.
4. Run the dry-run planning command.
5. Run the tiny test into `dataset_test_openvid`.
6. Inspect logs and `upstream_structure_verification.json`.
7. Run the full non-dry-run command only when you intentionally want the heavy stage.
