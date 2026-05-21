# Upstream file map

| Upstream path | WanCanvas path | Purpose | Notes |
|---|---|---|---|
| `diffsynth/` | `diffsynth/` | DiffSynth runtime package, model loaders, Wan pipelines, tokenizer configs | Imported as a full source package snapshot. |
| `diffsynth/data/` | `diffsynth/data/` | Package-local dataset/video helper module used by `diffsynth.__init__` | Copied explicitly after validation caught that a generic `data` exclude pattern had skipped it. |
| `src/` | `src/` | UCPE app-layer training/runtime/evaluation entrypoints and camera-control glue | `src/main.py` demo default path adjusted to `configs/ucpe/demo/teaser.json`. |
| `src/camera_control.py` | `src/camera_control.py` | UCPE-specific camera/control adapter patching | Preserved for future adapter inspection; no layout-attention changes added. |
| `scripts/train.sh` | `scripts/ucpe/train.sh` | Upstream training entry script | Relocated under `scripts/ucpe/` and patched for path-safe sourcing. |
| `scripts/predict.sh` | `scripts/ucpe/predict.sh` | Upstream prediction entry script | Relocated under `scripts/ucpe/` and patched for path-safe sourcing. |
| `scripts/demo.sh` | `scripts/ucpe/demo.sh` | Upstream demo inference driver | Relocated under `scripts/ucpe/`; demo JSON paths updated to `configs/ucpe/demo/`. |
| `scripts/evaluate.sh` | `scripts/ucpe/evaluate.sh` | Upstream evaluation script wrapper | Relocated under `scripts/ucpe/` and patched for path-safe sourcing. |
| `scripts/inference.py` | `scripts/ucpe/inference.py` | Direct Python inference example against the imported DiffSynth Wan pipeline | Left functionally upstream-like; still contains Wan2.1-oriented checkpoint examples. |
| `scripts/set_Wan2.1-T2V-1.3B.sh` | `scripts/ucpe/set_Wan2.1-T2V-1.3B.sh` | Shell preset exporting Wan2.1 baseline env vars | Preserved as the imported baseline profile preset. |
| `demo/lens.json` | `configs/ucpe/demo/lens.json` | Demo camera/lens control input | Relocated into repo-local config area. |
| `demo/pose.json` | `configs/ucpe/demo/pose.json` | Demo pose-control input | Relocated into repo-local config area. |
| `demo/teaser.json` | `configs/ucpe/demo/teaser.json` | Demo teaser input | Relocated into repo-local config area. |
| _(new local file)_ | `configs/ucpe/wan_model_profiles.example.yaml` | Placeholder profile layer for Wan2.1 baseline vs Wan2.2 future support | Added locally; not copied from upstream. |
| `README.md` | `docs/upstream_ucpe/reference/README.upstream.md` | Upstream project/training reference | Kept as local reference instead of replacing a repo-root README. |
| `LICENSE` | `docs/upstream_ucpe/reference/LICENSE.upstream` | Upstream license reference | Kept with imported snapshot docs. |
| `requirements.txt` | `docs/upstream_ucpe/reference/requirements.upstream.txt` | Upstream environment reference | Copied for later environment reconstruction; not installed here. |
| `setup.py` | `docs/upstream_ucpe/reference/setup.upstream.py` | Upstream packaging/reference metadata | Copied for inspection only. |
| `data/` | _(not imported)_ | Upstream datasets / cached data | Intentionally skipped to avoid heavy, non-source artifacts. |
| `thirdparty/` | _(not imported)_ | Large external dependencies and auxiliary projects | Intentionally skipped in this import pass. |
| `tools/` | _(not imported)_ | Dataset curation / preprocessing utilities | Skipped because this task focused on DiffSynth/Wan runtime-training structure. |
| `images/` | _(not imported)_ | Documentation images/media | Skipped to keep the import lightweight. |
| `.git`, `.gitmodules`, `.github` | _(not imported)_ | Upstream VCS/hosting metadata | Explicitly excluded to avoid nested-repo state. |
