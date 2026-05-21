from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from typing import Any, Mapping, Optional


def _load_contract_symbols():
    try:
        from diffsynth.models.wan_video_outpaint_contract import (
            LAYOUT_CONTRACT_VERSION as contract_version,
            LAYOUT_ENCODER_ARCHITECTURE as architecture_id,
            layout_state_looks_legacy as legacy_probe,
        )
        return contract_version, architecture_id, legacy_probe
    except ImportError:  # pragma: no cover - validator / direct-load fallback
        contract_path = Path(__file__).resolve().parents[2] / "diffsynth" / "models" / "wan_video_outpaint_contract.py"
        module_name = "_wan_video_outpaint_contract_examples"
        module = sys.modules.get(module_name)
        if module is None:
            spec = importlib.util.spec_from_file_location(module_name, contract_path)
            if spec is None or spec.loader is None:
                raise ImportError(f"Could not load layout contract from {contract_path}")
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            spec.loader.exec_module(module)
        return (
            module.LAYOUT_CONTRACT_VERSION,
            module.LAYOUT_ENCODER_ARCHITECTURE,
            module.layout_state_looks_legacy,
        )


LAYOUT_CONTRACT_VERSION, LAYOUT_ENCODER_ARCHITECTURE, layout_state_looks_legacy = _load_contract_symbols()


def assert_supported_layout_checkpoint(state: Mapping[str, Any], *, consumer: str) -> None:
    layout_state = state.get("layout_encoder")
    rre_state = state.get("rre_encoder")
    if layout_state is None or rre_state is None:
        raise RuntimeError(
            "Checkpoint is missing the canonical layout stack state. "
            f"This {consumer} path requires both `layout_encoder` and `rre_encoder` for the SAM/QFormer layout stack."
        )

    contract_version = int(state.get("layout_contract_version", 0) or 0)
    architecture = state.get("layout_encoder_architecture")
    if (
        contract_version < int(LAYOUT_CONTRACT_VERSION)
        or architecture != LAYOUT_ENCODER_ARCHITECTURE
        or layout_state_looks_legacy(layout_state)
    ):
        raise RuntimeError(
            "Unsupported legacy latent-layout checkpoint detected. "
            f"This {consumer} path requires layout_contract_version={LAYOUT_CONTRACT_VERSION} and "
            f"layout_encoder_architecture={LAYOUT_ENCODER_ARCHITECTURE!r}."
        )
