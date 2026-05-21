# UCPE import report

## Summary
Imported a clean source snapshot of the UCPE repository's DiffSynth-based Wan runtime/training structure into this WanCanvas working tree for inspection and future integration work.

The imported snapshot preserves the upstream UCPE baseline around Wan2.1-style training while avoiding nested git metadata, checkpoints, datasets, generated outputs, and large third-party bundles.

Imported source focused on:
- `diffsynth/` runtime/model/pipeline package
- `src/` UCPE training/runtime entrypoints and camera-control glue
- `scripts/ucpe/` upstream shell/Python entry scripts
- `configs/ucpe/` small demo/config assets plus a model-profile placeholder
- `docs/upstream_ucpe/` reference docs and import notes

## Source
- Upstream repo URL: https://github.com/chengzhag/UCPE
- Upstream commit hash: `6e2c1e5ad236cac4c153dda60a3e52cb38b7f011`

## Copied directories/files
```text
WanCanvas/
├── diffsynth/
│   ├── configs/
│   ├── controlnets/
│   ├── data/
│   ├── distributed/
│   ├── extensions/
│   ├── lora/
│   ├── models/
│   ├── pipelines/
│   ├── processors/
│   ├── prompters/
│   ├── schedulers/
│   ├── tokenizer_configs/
│   ├── trainers/
│   ├── utils/
│   └── vram_management/
├── src/
│   ├── cache.py
│   ├── camera_control.py
│   ├── dataset.py
│   ├── evaluate.py
│   └── main.py
├── scripts/
│   └── ucpe/
│       ├── demo.sh
│       ├── evaluate.sh
│       ├── inference.py
│       ├── predict.sh
│       ├── set_Wan2.1-T2V-1.3B.sh
│       └── train.sh
├── configs/
│   └── ucpe/
│       ├── demo/
│       │   ├── lens.json
│       │   ├── pose.json
│       │   └── teaser.json
│       └── wan_model_profiles.example.yaml
└── docs/
    └── upstream_ucpe/
        ├── DIFFSYNTH_WAN_COMPATIBILITY_NOTES.md
        ├── IMPORT_REPORT.md
        ├── UPSTREAM_FILE_MAP.md
        └── reference/
            ├── LICENSE.upstream
            ├── README.upstream.md
            ├── requirements.upstream.txt
            └── setup.upstream.py
```

## Skipped directories/files
Intentionally skipped to keep the import clean, pushable, and source-only:

- Git metadata:
  - `.git/`
  - `.gitmodules`
  - `.github/`
- Large or non-source upstream trees:
  - `data/`
  - `thirdparty/`
  - `tools/`
  - `images/`
- Generated/runtime directories:
  - `outputs/`
  - `runs/`
  - `logs/`
  - `wandb/`
- Prohibited or heavyweight artifact types:
  - `*.pt`, `*.pth`, `*.ckpt`, `*.safetensors`, `*.bin`
  - `*.mp4`, `*.mov`, `*.avi`, `*.mkv`
  - `*.tar`, `*.tar.gz`, `*.zip`
  - `*.npy`, `*.npz`, `*.pkl`, `*.webdataset`
- Example skipped upstream paths observed during inspection:
  - `data/UCPE/PanShot/pose-test/*.npy`
  - `thirdparty/Q-Align/playground/data/training_sft/*.json`
  - `thirdparty/UniK3D/assets/demo/scannet.npy`
  - `thirdparty/vipe/assets/examples/*.mp4`

Retained intentionally despite size because they are part of the imported runtime source snapshot rather than model weights:
- `diffsynth/tokenizer_configs/`

## Conflicts avoided
- No existing `diffsynth/`, `src/`, `scripts/`, `configs/`, or `docs/` source trees were present in this working directory, so no upstream paths had to be redirected to `upstream_ucpe/`.
- No existing WanCanvas files were overwritten silently.
- The imported shell scripts were relocated under `scripts/ucpe/` and patched only for path safety.
- `src/main.py` was minimally adjusted so demo-mode defaults point at `configs/ucpe/demo/teaser.json` instead of the upstream `demo/teaser.json` path.
- `diffsynth/data/` was copied explicitly after validation caught that a generic `data` exclude pattern had omitted this package-local source directory.

## Validation
Commands run and observed results:

```bash
pwd
git status --short
find . -mindepth 2 \( -name ".git" -o -name ".gitmodules" \) -print
find . -type f \( -name "*.pt" -o -name "*.pth" -o -name "*.ckpt" -o -name "*.safetensors" -o -name "*.bin" -o -name "*.mp4" -o -name "*.tar" -o -name "*.zip" \) | head -100
python - <<'PY'
from pathlib import Path
print("WanCanvas root:", Path.cwd())
print("diffsynth exists:", Path("diffsynth").exists())
print("src exists:", Path("src").exists())
print("scripts/ucpe exists:", Path("scripts/ucpe").exists())
print("configs/ucpe exists:", Path("configs/ucpe").exists())
print("docs/upstream_ucpe exists:", Path("docs/upstream_ucpe").exists())
PY
python -m compileall diffsynth src scripts/ucpe
python - <<'PY'
import sys
sys.path.insert(0, '.')
for name in ['diffsynth', 'src.main']:
    try:
        __import__(name)
        print(f"import {name}: OK")
    except Exception as exc:
        print(f"import {name}: FAIL -> {type(exc).__name__}: {exc}")
PY
```

Results:
- `pwd`: confirmed work stayed inside the requested WanCanvas directory.
- `git status --short`: **failed** because this directory is not currently an initialized git repo/worktree in the provided environment.
- `find ... .git/.gitmodules`: **no nested git metadata found** under imported paths.
- prohibited-artifact scan: **no matching copied checkpoint/media/archive files found**.
- path existence checks: `diffsynth/`, `src/`, `scripts/ucpe/`, `configs/ucpe/`, and `docs/upstream_ucpe/` all exist.
- `python -m compileall diffsynth src scripts/ucpe`: **succeeded**.
- light imports:
  - `import diffsynth`: failed on missing environment dependency `imageio`
  - `import src.main`: failed on missing environment dependency `lightning`

## Current status
Ready now:
- UCPE DiffSynth/Wan source snapshot is present directly in the WanCanvas tree.
- No nested `.git` or `.gitmodules` metadata remains under imported directories.
- No copied checkpoints, archives, or media artifacts were found by the required scan.
- Upstream Wan2.1 baseline assumptions were preserved in code/scripts.
- Wan2.2-related hooks already present in the imported DiffSynth snapshot were documented in compatibility notes.

Not yet verified:
- End-to-end execution of UCPE training/inference entrypoints.
- Dependency-complete Python environment.
- Wan2.2/TI2V-5B training compatibility through the UCPE training entrypoints.

## Next steps
- Verify baseline UCPE/DiffSynth Wan training entrypoint.
- Add clean Wan model-profile config layer.
- Add Wan2.2/TI2V compatibility after verifying DiffSynth block classes.
- Later: implement Layout Cross-Attn adapter using LLE + RRE.
