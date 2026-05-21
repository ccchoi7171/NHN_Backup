from __future__ import annotations

"""Deterministic validator for the SAM-backed Wan layout stack.

This tool focuses on the public architectural contract of the outpaint layout branch:
- SAM/mock anchor features -> explicit layout extraction -> LayoutQFormer
- RRE encoding + explicit fusion -> LayoutConditioningPayload
- WanOutpaintLayoutAttention contract
- DiT residual seam parity with `layout_alpha=0`

The validator avoids heavyweight package imports by loading only the edited modules directly.
That keeps the smoke reproducible even in stripped-down environments where the full training
stack is not installed.
"""

import argparse
import ast
import importlib.util
import inspect
import json
import sys
import types
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import torch
import torch.nn as nn

THIS_FILE = Path(__file__).resolve()
DIFFSYNTH_ROOT = THIS_FILE.parents[3]
LAYOUT_PATH = DIFFSYNTH_ROOT / "diffsynth" / "models" / "wan_video_outpaint_layout.py"
DIT_PATH = DIFFSYNTH_ROOT / "diffsynth" / "models" / "wan_video_dit.py"
PIPELINE_PATH = DIFFSYNTH_ROOT / "diffsynth" / "pipelines" / "wan_video_outpaint.py"
TRAIN_SUPPORT_PATH = THIS_FILE.parents[1] / "model_training" / "train_support.py"
TRAIN_RUNTIME_PATH = THIS_FILE.parents[1] / "model_training" / "train_runtime.py"
TRAIN_BATCH_PATH = THIS_FILE.parents[1] / "model_training" / "train_batch.py"
INFER_RUNTIME_PATH = THIS_FILE.parents[1] / "inference" / "infer_runtime.py"
INFER_ROUNDS_PATH = THIS_FILE.parents[1] / "inference" / "infer_rounds.py"
COMMON_LAYOUT_CONTRACT_PATH = THIS_FILE.parents[1] / "common_layout_contract.py"


def _load_layout_module():
    spec = importlib.util.spec_from_file_location("wan_layout_validation", LAYOUT_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load layout module from {LAYOUT_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _load_module(module_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _load_repeat_helpers(layout_module):
    source = PIPELINE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(PIPELINE_PATH))
    helper_nodes = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in {"_repeat_batch_tensor", "_repeat_layout_batch"}
    ]
    helper_module = ast.Module(body=helper_nodes, type_ignores=[])
    namespace = {
        "torch": torch,
        "Any": Any,
        "Dict": Dict,
        "Optional": Optional,
        "Union": __import__("typing").Union,
        "TensorMapping": Mapping,
        "LayoutConditioningPayload": layout_module.LayoutConditioningPayload,
    }
    exec(compile(helper_module, str(PIPELINE_PATH), "exec"), namespace)
    return namespace["_repeat_batch_tensor"], namespace["_repeat_layout_batch"]


def _load_dit_module(layout_module):
    for name in ["diffsynth", "diffsynth.models", "diffsynth.core", "diffsynth.core.gradient"]:
        if name not in sys.modules:
            package = types.ModuleType(name)
            package.__path__ = []
            sys.modules[name] = package

    camera_mod = types.ModuleType("diffsynth.models.wan_video_camera_controller")

    class SimpleAdapter(nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()

        def forward(self, x):
            return [x]

    camera_mod.SimpleAdapter = SimpleAdapter
    sys.modules[camera_mod.__name__] = camera_mod

    wantodance_mod = types.ModuleType("diffsynth.models.wantodance")

    class WanToDanceRotaryEmbedding(nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()

    class WanToDanceMusicEncoderLayer(nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()

        def forward(self, x, *args, **kwargs):
            return x

    wantodance_mod.WanToDanceRotaryEmbedding = WanToDanceRotaryEmbedding
    wantodance_mod.WanToDanceMusicEncoderLayer = WanToDanceMusicEncoderLayer
    sys.modules[wantodance_mod.__name__] = wantodance_mod

    gradient_mod = sys.modules["diffsynth.core.gradient"]
    gradient_mod.gradient_checkpoint_forward = (
        lambda model, use_gradient_checkpointing, use_gradient_checkpointing_offload, *args, **kwargs: model(*args, **kwargs)
    )

    sys.modules["diffsynth.models.wan_video_outpaint_layout"] = layout_module
    spec = importlib.util.spec_from_file_location("diffsynth.models.wan_video_dit", DIT_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load DiT module from {DIT_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.FLASH_ATTN_2_AVAILABLE = False
    module.FLASH_ATTN_3_AVAILABLE = False
    module.SAGE_ATTN_AVAILABLE = False
    return module


def _make_anchor_features(batch: int = 2, frames: int = 3, spatial_tokens: int = 256, feature_dim: int = 256) -> torch.Tensor:
    torch.manual_seed(7)
    return torch.randn(batch, frames, spatial_tokens, feature_dim)


def _make_relative_position(batch: int = 2) -> torch.Tensor:
    values = [
        [0.0, 32.0, 512.0, 512.0, 512.0, 512.0],
        [16.0, -16.0, 512.0, 512.0, 512.0, 512.0],
    ]
    return torch.tensor(values[:batch], dtype=torch.float32)


def _record(gates: List[Dict[str, Any]], gate: str, ok: bool, detail: Dict[str, Any]) -> None:
    gates.append({"gate": gate, "pass": bool(ok), **detail})
    if not ok:
        raise AssertionError(f"{gate} failed: {detail}")


def run_validation() -> Dict[str, Any]:
    layout_mod = _load_layout_module()
    gates: List[Dict[str, Any]] = []

    torch.manual_seed(42)
    encoder = layout_mod.SAMLayoutEncoder(dim=1536, num_tokens=64)
    anchor_features = _make_anchor_features()
    layout_out = encoder(anchor_features=anchor_features, return_dict=True)
    relative_position = _make_relative_position()
    rre_encoder = layout_mod.RREEncoder(dim=1536)
    rre_fusion = layout_mod.RREFusion(dim=1536)
    relative_position_emb = rre_encoder(relative_position)
    payload = layout_mod.LayoutConditioningPayload(
        layout_tokens_pre_rre=layout_out["layout_tokens_pre_rre"],
        relative_position=relative_position,
        relative_position_emb=relative_position_emb,
        layout_memory_tokens=rre_fusion(layout_out["layout_tokens_pre_rre"], relative_position_emb),
        layout_spatial_fine_tokens=layout_out["layout_spatial_fine_tokens"],
        layout_spatial_coarse_tokens=layout_out["layout_spatial_coarse_tokens"],
        layout_spatial_grid_hw=layout_out["layout_spatial_grid_hw"],
        condition_mask_tokens=torch.ones(2, 128),
    )

    _record(
        gates,
        "gate3_layout_payload",
        isinstance(payload, layout_mod.LayoutConditioningPayload)
        and payload.layout_contract_version == 2
        and tuple(payload.layout_memory_tokens.shape) == (2, 64, 1536)
        and tuple(payload.layout_spatial_fine_tokens.shape) == (2, 48, 1536)
        and tuple(payload.layout_spatial_coarse_tokens.shape) == (2, 12, 1536),
        {
            "payload_type": type(payload).__name__,
            "layout_contract_version": payload.layout_contract_version,
            "layout_memory_tokens_shape": list(payload.layout_memory_tokens.shape),
            "layout_spatial_fine_shape": list(payload.layout_spatial_fine_tokens.shape),
            "layout_spatial_coarse_shape": list(payload.layout_spatial_coarse_tokens.shape),
            "layout_spatial_grid_hw": list(payload.layout_spatial_grid_hw),
        },
    )

    named_trainables = [name for name, param in encoder.named_parameters() if param.requires_grad]
    _record(
        gates,
        "gate4_frozen_sam_boundary",
        all("sam_anchor_encoder" not in name for name in named_trainables),
        {
            "trainable_param_count": len(named_trainables),
            "trainable_param_sample": named_trainables[:8],
            "sam_runtime_configured": bool(encoder.sam_anchor_encoder.is_configured),
        },
    )

    extractor_out = encoder.layout_extractor(anchor_features, return_dict=True)
    _record(
        gates,
        "gate5_layout_extractor",
        tuple(extractor_out["layout_features"].shape) == (2, 48, 1024)
        and extractor_out["tokens_per_frame"] == 16,
        {
            "layout_features_shape": list(extractor_out["layout_features"].shape),
            "reduced_grid_hw": list(extractor_out["reduced_grid_hw"]),
            "tokens_per_frame": int(extractor_out["tokens_per_frame"]),
        },
    )

    qformer = encoder.q_former
    qformer_out_a = qformer(extractor_out["layout_features"])
    qformer_out_b = qformer(extractor_out["layout_features"])
    malformed_error = None
    try:
        qformer(torch.randn(2, 48, 999))
    except ValueError as exc:  # expected
        malformed_error = str(exc)
    _record(
        gates,
        "gate6_qformer",
        tuple(qformer_out_a.shape) == (2, 64, 1536)
        and torch.allclose(qformer_out_a, qformer_out_b)
        and malformed_error is not None,
        {
            "layout_tokens_pre_rre_shape": list(qformer_out_a.shape),
            "deterministic": bool(torch.allclose(qformer_out_a, qformer_out_b)),
            "malformed_error": malformed_error,
        },
    )

    spatial_fine = layout_out["layout_spatial_fine_tokens"]
    spatial_coarse = layout_out["layout_spatial_coarse_tokens"]
    spatial_grid_hw = layout_out["layout_spatial_grid_hw"]
    projected_layout_features = qformer.project_layout_features(extractor_out["layout_features"])
    coarse_expected = encoder._pool_spatial_tokens_2x2(projected_layout_features, grid_hw=spatial_grid_hw)  # noqa: SLF001
    encoder_forward_source = inspect.getsource(layout_mod.SAMLayoutEncoder.forward)
    qformer_source = inspect.getsource(layout_mod.LayoutQFormer.project_layout_features)
    _record(
        gates,
        "gate20_spatial_fine_source",
        tuple(spatial_fine.shape) == (2, 48, 1536)
        and spatial_fine.shape[1] != qformer_out_a.shape[1]
        and torch.allclose(spatial_fine, projected_layout_features)
        and extractor_out["layout_features"].shape[1] == spatial_fine.shape[1]
        and 'layout_stage["layout_features"]' in encoder_forward_source
        and "return self.proj_in(layout_features)" in qformer_source,
        {
            "layout_spatial_fine_shape": list(spatial_fine.shape),
            "layout_tokens_pre_rre_shape": list(qformer_out_a.shape),
            "pre_qformer_source_confirmed": bool(torch.allclose(spatial_fine, projected_layout_features)),
        },
    )
    tokens_per_frame = spatial_grid_hw[0] * spatial_grid_hw[1]
    _record(
        gates,
        "gate21_spatial_grid_contract",
        tuple(spatial_grid_hw) == (4, 4)
        and spatial_fine.shape[1] % tokens_per_frame == 0
        and (spatial_fine.shape[1] // tokens_per_frame) == 3,
        {
            "layout_spatial_grid_hw": list(spatial_grid_hw),
            "tokens_per_frame": int(tokens_per_frame),
            "num_frames": int(spatial_fine.shape[1] // tokens_per_frame),
        },
    )
    _record(
        gates,
        "gate22_spatial_coarse_pooling",
        tuple(spatial_coarse.shape) == (2, 12, 1536) and torch.allclose(spatial_coarse, coarse_expected),
        {
            "layout_spatial_coarse_shape": list(spatial_coarse.shape),
            "coarse_matches_grid_pooling": bool(torch.allclose(spatial_coarse, coarse_expected)),
        },
    )

    invalid_rre_error = None
    try:
        rre_encoder(torch.randn(2, 5))
    except ValueError as exc:
        invalid_rre_error = str(exc)
    _record(
        gates,
        "gate7_rre",
        tuple(relative_position_emb.shape) == (2, 1, 1536) and invalid_rre_error is not None,
        {
            "relative_position_emb_shape": list(relative_position_emb.shape),
            "invalid_error": invalid_rre_error,
        },
    )

    prepare_source = inspect.getsource(layout_mod.WanOutpaintLayoutAttention._prepare_layout_sources)
    forward_source = inspect.getsource(layout_mod.WanOutpaintLayoutAttention.forward)
    _record(
        gates,
        "gate8_layout_attention_sources",
        (
            "relative_position_emb" in prepare_source
            and "layout_memory_tokens" in prepare_source
            and "layout_spatial_coarse_tokens" in prepare_source
            and "condition_token_roles" in prepare_source
            and "fine_memory = memory if memory is not None else layout_tokens_pre_rre" in forward_source
            and "spatial_coarse_memory" in forward_source
        ),
        {
            "prepare_layout_source_reads": [
                "layout_memory_tokens",
                "layout_spatial_coarse_tokens",
                "relative_position_emb",
                "condition_token_roles",
            ],
            "primary_memory_line_present": "fine_memory = memory if memory is not None else layout_tokens_pre_rre" in forward_source,
            "spatial_coarse_priority_line_present": "spatial_coarse_memory" in forward_source,
        },
    )

    attn = layout_mod.WanOutpaintLayoutAttention(dim=1536, num_heads=12)
    roles = torch.zeros((2, 128, 3), dtype=torch.float32)
    roles[..., 2] = 1.0
    payload_with_roles = layout_mod.LayoutConditioningPayload(
        layout_tokens_pre_rre=payload.layout_tokens_pre_rre,
        relative_position=payload.relative_position,
        relative_position_emb=payload.relative_position_emb,
        layout_memory_tokens=payload.layout_memory_tokens,
        layout_spatial_fine_tokens=payload.layout_spatial_fine_tokens,
        layout_spatial_coarse_tokens=payload.layout_spatial_coarse_tokens,
        layout_spatial_grid_hw=payload.layout_spatial_grid_hw,
        condition_mask_tokens=torch.zeros(2, 128),
        condition_token_roles=roles,
    )
    attn_out = attn(torch.randn(2, 128, 1536), payload_with_roles)
    invalid_mask_error = None
    try:
        bad_payload = layout_mod.LayoutConditioningPayload(
            layout_tokens_pre_rre=payload.layout_tokens_pre_rre,
            relative_position=payload.relative_position,
            relative_position_emb=payload.relative_position_emb,
            layout_memory_tokens=payload.layout_memory_tokens,
            layout_spatial_fine_tokens=payload.layout_spatial_fine_tokens,
            layout_spatial_coarse_tokens=payload.layout_spatial_coarse_tokens,
            layout_spatial_grid_hw=payload.layout_spatial_grid_hw,
            condition_mask_tokens=torch.ones(2, 64),
        )
        attn(torch.randn(2, 128, 1536), bad_payload)
    except ValueError as exc:
        invalid_mask_error = str(exc)
    invalid_role_error = None
    try:
        bad_role_payload = layout_mod.LayoutConditioningPayload(
            layout_tokens_pre_rre=payload.layout_tokens_pre_rre,
            relative_position=payload.relative_position,
            relative_position_emb=payload.relative_position_emb,
            layout_memory_tokens=payload.layout_memory_tokens,
            layout_spatial_fine_tokens=payload.layout_spatial_fine_tokens,
            layout_spatial_coarse_tokens=payload.layout_spatial_coarse_tokens,
            layout_spatial_grid_hw=payload.layout_spatial_grid_hw,
            condition_mask_tokens=torch.zeros(2, 128),
            condition_token_roles=torch.ones(2, 64, 2),
        )
        attn(torch.randn(2, 128, 1536), bad_role_payload)
    except ValueError as exc:
        invalid_role_error = str(exc)
    _record(
        gates,
        "gate9_layout_attention_contract",
        tuple(attn_out.shape) == (2, 128, 1536)
        and invalid_mask_error is not None
        and invalid_role_error is not None,
        {
            "attn_out_shape": list(attn_out.shape),
            "invalid_mask_error": invalid_mask_error,
            "invalid_role_error": invalid_role_error,
        },
    )

    dit_mod = _load_dit_module(layout_mod)
    block = dit_mod.DiTBlock(has_image_input=False, dim=1536, num_heads=12, ffn_dim=3072, enable_layout_attn=True)
    block.eval()
    block.layout_alpha.data.zero_()
    x = torch.randn(1, 128, 1536)
    context = torch.randn(1, 32, 1536)
    t_mod = torch.randn(1, 6, 1536)
    freqs = torch.randn(128, 1, 64, dtype=torch.complex64)
    payload_a = layout_mod.LayoutConditioningPayload(
        layout_tokens_pre_rre=torch.randn(1, 64, 1536),
        relative_position=torch.zeros(1, 6),
        relative_position_emb=torch.randn(1, 1, 1536),
        layout_memory_tokens=torch.randn(1, 64, 1536),
    )
    payload_b = layout_mod.LayoutConditioningPayload(
        layout_tokens_pre_rre=torch.randn(1, 64, 1536),
        relative_position=torch.ones(1, 6),
        relative_position_emb=torch.randn(1, 1, 1536),
        layout_memory_tokens=torch.randn(1, 64, 1536) * 3.0,
    )
    with torch.no_grad():
        out_a = block(x.clone(), context, t_mod, freqs, payload_a)
        out_b = block(x.clone(), context, t_mod, freqs, payload_b)
    _record(
        gates,
        "gate10_alpha0_parity",
        torch.allclose(out_a, out_b, atol=1e-4),
        {
            "parity_atol": 1e-4,
            "output_shape": list(out_a.shape),
        },
    )

    seam_block = dit_mod.DiTBlock(has_image_input=False, dim=1536, num_heads=12, ffn_dim=3072, enable_layout_attn=True)
    seam_block.eval()
    seam_block.layout_alpha.data.zero_()
    capture: Dict[str, torch.Tensor] = {}

    def fake_self_attn(input_x, freqs):
        return torch.ones_like(input_x)

    def fake_layout_attn(input_x, payload, freqs=None):
        return torch.full_like(input_x, 2.0)

    def fake_cross_attn(input_x, context):
        return torch.zeros_like(input_x)

    class IdentityFFN(nn.Module):
        def forward(self, input_x):
            return torch.zeros_like(input_x)

    orig_gate = seam_block.gate.forward

    def capture_gate(x_value, gate, residual):
        capture.setdefault("residual", residual.detach().clone())
        return orig_gate(x_value, gate, residual)

    seam_block.self_attn.forward = fake_self_attn  # type: ignore[method-assign]
    seam_block.layout_attn.forward = fake_layout_attn  # type: ignore[method-assign]
    seam_block.cross_attn.forward = fake_cross_attn  # type: ignore[method-assign]
    seam_block.ffn = IdentityFFN()
    seam_block.gate.forward = capture_gate  # type: ignore[method-assign]
    with torch.no_grad():
        seam_block(torch.randn(1, 8, 1536), torch.randn(1, 4, 1536), torch.randn(1, 6, 1536), torch.randn(8, 1, 64, dtype=torch.complex64), payload_a)
    expected_residual = torch.ones_like(capture["residual"])
    _record(
        gates,
        "gate11_self_attn_gate_precedes_layout",
        torch.allclose(capture["residual"], expected_residual),
        {
            "captured_residual_mean": float(capture["residual"].mean().item()),
            "expected_residual_mean": float(expected_residual.mean().item()),
        },
    )

    sequential_block = dit_mod.DiTBlock(
        has_image_input=False,
        dim=1536,
        num_heads=12,
        ffn_dim=3072,
        enable_layout_attn=True,
    )
    sequential_block.eval()
    sequential_block.layout_alpha.data.fill_(0.5)
    sequential_block.modulation.data.zero_()
    sequential_block.norm1 = nn.Identity()
    sequential_block.norm2 = nn.Identity()
    sequential_block.norm3 = nn.Identity()
    sequential_capture: Dict[str, torch.Tensor] = {}

    class AddConstant(nn.Module):
        def __init__(self, value: float):
            super().__init__()
            self.value = float(value)

        def forward(self, input_x):
            return input_x + self.value

    sequential_block.norm_layout = AddConstant(3.0)

    def sequential_self_attn(input_x, freqs):
        return torch.ones_like(input_x)

    def sequential_layout_attn(input_x, payload, freqs=None):
        sequential_capture["layout_input"] = input_x.detach().clone()
        return torch.full_like(input_x, 2.0)

    def sequential_cross_attn(input_x, context):
        return torch.zeros_like(input_x)

    class ZeroFFN(nn.Module):
        def forward(self, input_x):
            return torch.zeros_like(input_x)

    sequential_block.self_attn.forward = sequential_self_attn  # type: ignore[method-assign]
    sequential_block.layout_attn.forward = sequential_layout_attn  # type: ignore[method-assign]
    sequential_block.cross_attn.forward = sequential_cross_attn  # type: ignore[method-assign]
    sequential_block.ffn = ZeroFFN()
    sequential_block.gate.forward = lambda x_value, gate, residual: x_value + residual  # type: ignore[method-assign]
    sequential_payload = layout_mod.LayoutConditioningPayload(
        layout_tokens_pre_rre=payload.layout_tokens_pre_rre[:1],
        relative_position=payload.relative_position[:1],
        relative_position_emb=payload.relative_position_emb[:1],
        layout_memory_tokens=payload.layout_memory_tokens[:1],
        condition_mask_tokens=torch.zeros(1, 8),
        condition_token_roles=torch.tensor([[[0.0, 0.0, 1.0]]], dtype=torch.float32).expand(1, 8, 3).clone(),
    )
    with torch.no_grad():
        sequential_out = sequential_block(
            torch.zeros(1, 8, 1536),
            torch.randn(1, 4, 1536),
            torch.zeros(1, 6, 1536),
            torch.randn(8, 1, 64, dtype=torch.complex64),
            sequential_payload,
        )
    _record(
        gates,
        "gate12_post_self_layout_step",
        "self.norm_layout(x)" in inspect.getsource(dit_mod.DiTBlock.forward)
        and torch.allclose(sequential_capture["layout_input"], torch.full_like(sequential_capture["layout_input"], 4.0))
        and torch.allclose(sequential_out, torch.full_like(sequential_out, 2.0)),
        {
            "layout_input_mean": float(sequential_capture["layout_input"].mean().item()),
            "sequential_out_mean": float(sequential_out.mean().item()),
            "layout_norm_path_present": "self.norm_layout(x)" in inspect.getsource(dit_mod.DiTBlock.forward),
        },
    )

    activation_dim = 96
    activation_heads = 4
    activation_tokens = 16
    activation_memory_tokens = 8
    torch.manual_seed(123)
    activation_attn = layout_mod.WanOutpaintLayoutAttention(dim=activation_dim, num_heads=activation_heads)
    activation_x = torch.randn(1, activation_tokens, activation_dim, requires_grad=True)
    activation_memory = torch.randn(1, activation_memory_tokens, activation_dim)
    activation_pre_rre = torch.randn(1, activation_memory_tokens, activation_dim)
    roles_unknown = torch.tensor([[[0.0, 0.0, 1.0]]], dtype=torch.float32).expand(1, activation_tokens, 3).clone()
    roles_seam = torch.tensor([[[0.0, 1.0, 0.0]]], dtype=torch.float32).expand(1, activation_tokens, 3).clone()
    roles_known = torch.tensor([[[1.0, 0.0, 0.0]]], dtype=torch.float32).expand(1, activation_tokens, 3).clone()
    payload_rel_zero = layout_mod.LayoutConditioningPayload(
        layout_tokens_pre_rre=activation_pre_rre,
        relative_position=torch.zeros(1, 6),
        relative_position_emb=torch.zeros(1, 1, activation_dim),
        layout_memory_tokens=activation_memory,
        condition_mask_tokens=torch.zeros(1, activation_tokens),
        condition_token_roles=roles_unknown,
    )
    payload_rel_one = layout_mod.LayoutConditioningPayload(
        layout_tokens_pre_rre=activation_pre_rre,
        relative_position=torch.ones(1, 6),
        relative_position_emb=torch.ones(1, 1, activation_dim),
        layout_memory_tokens=activation_memory,
        condition_mask_tokens=torch.zeros(1, activation_tokens),
        condition_token_roles=roles_unknown,
    )
    payload_role_known = layout_mod.LayoutConditioningPayload(
        layout_tokens_pre_rre=activation_pre_rre,
        relative_position=torch.zeros(1, 6),
        relative_position_emb=torch.ones(1, 1, activation_dim),
        layout_memory_tokens=activation_memory,
        condition_mask_tokens=torch.zeros(1, activation_tokens),
        condition_token_roles=roles_known,
    )
    payload_role_seam = layout_mod.LayoutConditioningPayload(
        layout_tokens_pre_rre=activation_pre_rre,
        relative_position=torch.zeros(1, 6),
        relative_position_emb=torch.ones(1, 1, activation_dim),
        layout_memory_tokens=activation_memory,
        condition_mask_tokens=torch.zeros(1, activation_tokens),
        condition_token_roles=roles_seam,
    )
    payload_role_unknown = layout_mod.LayoutConditioningPayload(
        layout_tokens_pre_rre=activation_pre_rre,
        relative_position=torch.zeros(1, 6),
        relative_position_emb=torch.ones(1, 1, activation_dim),
        layout_memory_tokens=activation_memory,
        condition_mask_tokens=torch.zeros(1, activation_tokens),
        condition_token_roles=roles_unknown,
    )
    with torch.no_grad():
        rel_zero_out = activation_attn(activation_x.detach(), payload_rel_zero)
        rel_one_out = activation_attn(activation_x.detach(), payload_rel_one)
        known_out = activation_attn(activation_x.detach(), payload_role_known)
        seam_out = activation_attn(activation_x.detach(), payload_role_seam)
        unknown_out = activation_attn(activation_x.detach(), payload_role_unknown)

    grad_loss = activation_attn(activation_x, payload_role_unknown).square().mean()
    grad_loss.backward()
    q_grad = activation_attn.q.weight.grad
    k_grad = activation_attn.k.weight.grad
    v_grad = activation_attn.v.weight.grad
    o_grad = activation_attn.o.weight.grad
    _record(
        gates,
        "gate16_layout_grad_flow",
        all(
            grad is not None and torch.isfinite(grad).all()
            for grad in (q_grad, k_grad, v_grad, o_grad)
        ),
        {
            "q_grad_norm": 0.0 if q_grad is None else float(q_grad.norm().item()),
            "k_grad_norm": 0.0 if k_grad is None else float(k_grad.norm().item()),
            "v_grad_norm": 0.0 if v_grad is None else float(v_grad.norm().item()),
            "o_grad_norm": 0.0 if o_grad is None else float(o_grad.norm().item()),
        },
    )
    _record(
        gates,
        "gate17_layout_condition_sensitivity",
        not torch.allclose(rel_zero_out, rel_one_out)
        and float(known_out.norm().item()) < float(seam_out.norm().item()) < float(unknown_out.norm().item()),
        {
            "relative_position_delta_l1": float((rel_zero_out - rel_one_out).abs().sum().item()),
            "known_norm": float(known_out.norm().item()),
            "seam_norm": float(seam_out.norm().item()),
            "unknown_norm": float(unknown_out.norm().item()),
        },
    )

    coarse_priority_attn = layout_mod.WanOutpaintLayoutAttention(dim=activation_dim, num_heads=activation_heads)
    coarse_priority_flags = {"fallback_called": False}

    def coarse_fallback_builder(layout_tokens):
        coarse_priority_flags["fallback_called"] = True
        return layout_tokens.mean(dim=1, keepdim=True)

    coarse_priority_attn._build_coarse_layout_tokens = coarse_fallback_builder  # type: ignore[method-assign]
    payload_with_spatial_coarse = layout_mod.LayoutConditioningPayload(
        layout_tokens_pre_rre=activation_pre_rre,
        relative_position=torch.zeros(1, 6),
        relative_position_emb=torch.ones(1, 1, activation_dim),
        layout_memory_tokens=activation_memory,
        layout_spatial_fine_tokens=torch.randn(1, 12, activation_dim),
        layout_spatial_coarse_tokens=torch.randn(1, 3, activation_dim),
        layout_spatial_grid_hw=(2, 2),
        condition_mask_tokens=torch.zeros(1, activation_tokens),
        condition_token_roles=roles_unknown,
    )
    with torch.no_grad():
        coarse_priority_attn(activation_x.detach(), payload_with_spatial_coarse)
    spatial_coarse_skipped_fallback = not coarse_priority_flags["fallback_called"]
    coarse_priority_flags["fallback_called"] = False
    payload_without_spatial_coarse = layout_mod.LayoutConditioningPayload(
        layout_tokens_pre_rre=activation_pre_rre,
        relative_position=torch.zeros(1, 6),
        relative_position_emb=torch.ones(1, 1, activation_dim),
        layout_memory_tokens=activation_memory,
        condition_mask_tokens=torch.zeros(1, activation_tokens),
        condition_token_roles=roles_unknown,
    )
    with torch.no_grad():
        coarse_priority_attn(activation_x.detach(), payload_without_spatial_coarse)
    _record(
        gates,
        "gate23_spatial_coarse_priority",
        spatial_coarse_skipped_fallback and coarse_priority_flags["fallback_called"],
        {
            "spatial_coarse_skipped_fallback": spatial_coarse_skipped_fallback,
            "slot_fallback_used_when_missing": coarse_priority_flags["fallback_called"],
        },
    )

    live_block = dit_mod.DiTBlock(
        has_image_input=False,
        dim=activation_dim,
        num_heads=activation_heads,
        ffn_dim=activation_dim * 2,
        enable_layout_attn=True,
    )
    live_block.eval()
    live_block.modulation.data.zero_()
    live_block.norm1 = nn.Identity()
    live_block.norm2 = nn.Identity()
    live_block.norm3 = nn.Identity()
    live_block.norm_layout = nn.Identity()
    live_block.gate.forward = lambda x_value, gate, residual: x_value + residual  # type: ignore[method-assign]
    live_block.self_attn.forward = lambda input_x, freqs: torch.zeros_like(input_x)  # type: ignore[method-assign]
    live_block.layout_attn.forward = lambda input_x, payload, freqs=None: torch.ones_like(input_x)  # type: ignore[method-assign]
    live_block.cross_attn.forward = lambda input_x, context: torch.zeros_like(input_x)  # type: ignore[method-assign]
    live_block.ffn = ZeroFFN()
    live_payload = layout_mod.LayoutConditioningPayload(
        layout_tokens_pre_rre=activation_pre_rre,
        relative_position=torch.zeros(1, 6),
        relative_position_emb=torch.ones(1, 1, activation_dim),
        layout_memory_tokens=activation_memory,
        condition_mask_tokens=torch.zeros(1, activation_tokens),
        condition_token_roles=roles_unknown,
    )
    live_x = torch.zeros(1, activation_tokens, activation_dim)
    live_context = torch.zeros(1, 4, activation_dim)
    live_t_mod = torch.zeros(1, 6, activation_dim)
    live_freqs = torch.randn(activation_tokens, 1, activation_dim // activation_heads // 2, dtype=torch.complex64)
    with torch.no_grad():
        live_block.layout_alpha.data.zero_()
        alpha_zero_out = live_block(live_x.clone(), live_context, live_t_mod, live_freqs, live_payload)
        live_block.layout_alpha.data.fill_(0.125)
        alpha_live_out = live_block(live_x.clone(), live_context, live_t_mod, live_freqs, live_payload)
    _record(
        gates,
        "gate18_layout_alpha_live_path",
        torch.allclose(alpha_zero_out, torch.zeros_like(alpha_zero_out))
        and torch.allclose(alpha_live_out, torch.full_like(alpha_live_out, 0.125)),
        {
            "alpha_zero_out_mean": float(alpha_zero_out.mean().item()),
            "alpha_live_out_mean": float(alpha_live_out.mean().item()),
        },
    )

    activation_block = dit_mod.DiTBlock(
        has_image_input=False,
        dim=activation_dim,
        num_heads=activation_heads,
        ffn_dim=activation_dim * 2,
        enable_layout_attn=True,
    )
    activation_block.train()
    activation_block.layout_alpha.data.fill_(1e-3)
    activation_block_out = activation_block(
        torch.randn(1, activation_tokens, activation_dim),
        torch.randn(1, 6, activation_dim),
        torch.randn(1, 6, activation_dim),
        torch.randn(activation_tokens, 1, activation_dim // activation_heads // 2, dtype=torch.complex64),
        payload_role_unknown,
    )
    activation_block_out.square().mean().backward()
    layout_alpha_grad = activation_block.layout_alpha.grad
    _record(
        gates,
        "gate19_layout_alpha_backward",
        bool(activation_block.layout_alpha.requires_grad)
        and layout_alpha_grad is not None
        and torch.isfinite(layout_alpha_grad).all(),
        {
            "layout_alpha_requires_grad": bool(activation_block.layout_alpha.requires_grad),
            "layout_alpha_grad": None if layout_alpha_grad is None else float(layout_alpha_grad.item()),
        },
    )

    train_support_mod = _load_module("train_support_validation", TRAIN_SUPPORT_PATH)
    train_support_mod._assert_supported_layout_checkpoint(  # noqa: SLF001
        {
            "layout_contract_version": 2,
            "layout_encoder_architecture": "sam_qformer_v1",
            "layout_encoder": encoder.state_dict(),
            "rre_encoder": rre_encoder.state_dict(),
        }
    )
    encoder_reloaded = layout_mod.SAMLayoutEncoder(dim=1536, num_tokens=64)
    rre_reloaded = layout_mod.RREEncoder(dim=1536)
    encoder_reloaded.load_state_dict(encoder.state_dict(), strict=True)
    rre_reloaded.load_state_dict(rre_encoder.state_dict(), strict=True)
    legacy_error = None
    try:
        train_support_mod._assert_supported_layout_checkpoint(  # noqa: SLF001
            {
                "layout_contract_version": 1,
                "layout_encoder_architecture": "legacy",
                "layout_encoder": {"latent_stem.weight": torch.randn(1)},
                "rre_encoder": rre_encoder.state_dict(),
            }
        )
    except RuntimeError as exc:
        legacy_error = str(exc)

    missing_state_error = None
    try:
        train_support_mod._assert_supported_layout_checkpoint(  # noqa: SLF001
            {
                "layout_contract_version": 2,
                "layout_encoder_architecture": "sam_qformer_v1",
                "layout_encoder": encoder.state_dict(),
            }
        )
    except RuntimeError as exc:
        missing_state_error = str(exc)

    infer_runtime_source = INFER_RUNTIME_PATH.read_text(encoding="utf-8")
    common_contract_source = COMMON_LAYOUT_CONTRACT_PATH.read_text(encoding="utf-8")
    _record(
        gates,
        "gate13_checkpoint_contract",
        legacy_error is not None
        and missing_state_error is not None
        and 'consumer="inference"' in infer_runtime_source
        and "`layout_encoder` and `rre_encoder`" in common_contract_source,
        {
            "legacy_error": legacy_error,
            "missing_state_error": missing_state_error,
            "layout_state_reloaded": True,
        },
    )

    repeat_batch_tensor, repeat_layout_batch = _load_repeat_helpers(layout_mod)
    repeated_payload = repeat_layout_batch(
        layout_mod.LayoutConditioningPayload(
            layout_tokens_pre_rre=payload.layout_tokens_pre_rre[:1],
            relative_position=payload.relative_position[:1],
            relative_position_emb=payload.relative_position_emb[:1],
            layout_memory_tokens=payload.layout_memory_tokens[:1],
            layout_spatial_fine_tokens=payload.layout_spatial_fine_tokens[:1],
            layout_spatial_coarse_tokens=payload.layout_spatial_coarse_tokens[:1],
            layout_spatial_grid_hw=payload.layout_spatial_grid_hw,
            condition_mask_tokens=torch.ones(1, 128),
            condition_token_roles=torch.tensor([[[0.0, 0.0, 1.0]]], dtype=torch.float32).expand(1, 128, 3).clone(),
            meta=[{"tile": 0}],
        ),
        2,
    )
    repeat_type_ok = isinstance(repeated_payload, layout_mod.LayoutConditioningPayload)
    repeat_meta_ok = repeat_type_ok and repeated_payload.meta == [{"tile": 0}, {"tile": 0}]
    repeat_shape_ok = (
        repeat_type_ok
        and tuple(repeated_payload.layout_memory_tokens.shape) == (2, 64, 1536)
        and tuple(repeated_payload.layout_spatial_fine_tokens.shape) == (2, 48, 1536)
        and tuple(repeated_payload.layout_spatial_coarse_tokens.shape) == (2, 12, 1536)
        and tuple(repeated_payload.condition_token_roles.shape) == (2, 128, 3)
    )
    _record(
        gates,
        "gate14_payload_repeat_helper",
        repeat_type_ok and repeat_meta_ok and repeat_shape_ok and repeat_batch_tensor(torch.ones(1, 3), 2).shape == (2, 3),
        {
            "repeat_type": type(repeated_payload).__name__ if repeated_payload is not None else None,
            "repeat_meta": repeated_payload.meta if repeated_payload is not None else None,
            "repeat_shape": list(repeated_payload.layout_memory_tokens.shape) if repeated_payload is not None else None,
        },
    )

    train_runtime_source = TRAIN_RUNTIME_PATH.read_text(encoding="utf-8")
    train_batch_source = TRAIN_BATCH_PATH.read_text(encoding="utf-8")
    infer_rounds_source = INFER_ROUNDS_PATH.read_text(encoding="utf-8")
    _record(
        gates,
        "gate15_helper_continuity",
        "configure_layout_backbone(" in train_runtime_source
        and "build_layout_conditioning_payload(" in infer_rounds_source
        and "layout_dit_input" in train_batch_source,
        {
            "train_runtime_has_configure_layout_backbone": "configure_layout_backbone(" in train_runtime_source,
            "infer_rounds_has_build_layout_conditioning_payload": "build_layout_conditioning_payload(" in infer_rounds_source,
            "train_batch_transports_layout_inputs": "layout_dit_input" in train_batch_source,
        },
    )

    return {
        "tool": str(THIS_FILE),
        "layout_module": str(LAYOUT_PATH),
        "dit_module": str(DIT_PATH),
        "gate_count": len(gates),
        "gates": gates,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate the staged SAM-backed Wan layout stack")
    parser.add_argument("--pretty", action="store_true", help="pretty-print JSON")
    args = parser.parse_args()
    result = run_validation()
    if args.pretty:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
