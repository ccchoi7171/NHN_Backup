# DiT-style LayoutAttn v2 train / inference upgrade plan

## Context
- This repo is currently evolving a **FollowYourCanvas-style outpainting pipeline on top of Wan DiT**.
- Current flow is effectively: `anchor -> SAM -> ExplicitLayoutExtractor -> LayoutQFormer -> RRE -> LayoutAttn -> Wan DiT`.
- This pass-1 plan upgrades that path to a more DiT-style layout conditioning design **without changing the current anchor-target training regime or tile-wise inference regime**.
- This document is intentionally short so **Ralph can make the final implementation-time decisions and validations**.
- Final implementation should expose the upgraded path through the **existing training / inference CLI entrypoints**, not by creating extra standalone scripts.

## 1. Current repo structure: actual file locations
- LayoutAttn / layout module facade
  - `diffsynth/models/wan_video_outpaint_attention.py`
  - `diffsynth/models/wan_video_outpaint_layout.py`
- LayoutQFormer / SAM / explicit layout extractor
  - `diffsynth/models/wan_video_outpaint_layout_encoder.py`
- RRE
  - `diffsynth/models/wan_video_outpaint_rre.py`
- Layout payload contract
  - `diffsynth/models/wan_video_outpaint_contract.py`
- Wan DiT block seam
  - `diffsynth/models/wan_video_dit.py`
- Train/infer payload builder + Gaussian merge
  - `diffsynth/pipelines/wan_video_outpaint.py`
  - `diffsynth/pipelines/wan_video_outpaint_condition_builder.py`
- Sample / mask / relative-position builder
  - `diffsynth/pipelines/wan_video_outpaint_sample_builder.py`
- Training CLI/runtime
  - `examples/wanvideo_outpaint/model_training/train.py`
  - `examples/wanvideo_outpaint/model_training/train_runtime.py`
  - `examples/wanvideo_outpaint/model_training/train_batch.py`
- Inference CLI/runtime
  - `examples/wanvideo_outpaint/inference/infer.py`
  - `examples/wanvideo_outpaint/inference/infer_runtime.py`
  - `examples/wanvideo_outpaint/inference/infer_rounds.py`
- Validators
  - `examples/wanvideo_outpaint/tools/validate_layout_stack.py`
  - `examples/wanvideo_outpaint/tools/validate_infer_round_engine.py`
  - `examples/wanvideo_outpaint/tools/validate_sample_condition_flow.py`

## 2. Current data flow summary
- **Train**: anchor-target pair -> mask/condition latent build -> anchor layout encode (`SAM -> ExplicitLayoutExtractor -> LayoutQFormer`) -> `RREEncoder` + `RREFusion` -> layout payload -> DiT block with current **parallel** self/layout seam.
- **Infer**: one anchor encode per round -> per-tile conditioning -> per-tile denoise -> Gaussian latent merge -> reclamp known region.
- Current inference already preserves the desired strengths:
  - tile-wise VRAM behavior
  - no full global canvas memory
  - no generated-neighbor attention memory

## 3. Target data flow summary
- Keep upstream sample format the same: **single anchor-target pair only**.
- Keep inference regime the same: **tile-wise denoise only**.
- Change the DiT seam to:
  - `Self-Attn -> LayoutAttn v2 -> Text-Attn -> FFN`
- Replace the current external-layout style with one expanded **LayoutAttn v2** that internally handles:
  - tile-aware layout retrieval
  - attention-native RRE (prefer Q/K modulation)
  - mask-aware known / seam / unknown gating
  - simple coarse/fine multi-scale layout tokens
- Keep seam improvement limited to **Gaussian-merge-based overlap synchronization**.

## 4. Minimum modification file list

### Required
- `diffsynth/models/wan_video_outpaint_attention.py`
- `diffsynth/models/wan_video_dit.py`
- `diffsynth/models/wan_video_outpaint_contract.py`
- `diffsynth/pipelines/wan_video_outpaint_condition_builder.py`
- `diffsynth/pipelines/wan_video_outpaint.py`
- validation tools under `examples/wanvideo_outpaint/tools/`

### CLI exposure at final implementation stage
- `examples/wanvideo_outpaint/model_training/train.py`
- `examples/wanvideo_outpaint/model_training/train_runtime.py`
- `examples/wanvideo_outpaint/inference/infer.py`
- `examples/wanvideo_outpaint/inference/infer_runtime.py`

### Prefer untouched in pass-1
- `diffsynth/models/wan_video_outpaint_layout_encoder.py`
- `diffsynth/models/wan_video_outpaint_rre.py`
- `diffsynth/pipelines/wan_video_outpaint_sample_builder.py`
- `examples/wanvideo_outpaint/model_training/train_batch.py`

## 5. LayoutAttn v2 internal structure
- Implement **in-place expansion** of the current layout attention path instead of scattering new external modules.
- Recommended pass-1 contract:
  - layout source stays `layout_tokens_pre_rre`
  - geometry source stays `relative_position_emb`
  - mask source expands from `condition_mask_tokens` to include token roles: `known / seam / unknown`
- Internal stages inside LayoutAttn v2:
  1. **Tile-aware retrieval**: build coarse/fine views from the existing layout token bank, not from extra neighbor memories.
  2. **Attention-native RRE**: use `relative_position_emb` mainly for Q/K-side modulation instead of relying on separate external fusion as the primary mechanism.
  3. **Mask-aware gate**: weaken or suppress layout influence on known tokens, keep strongest effect on unknown tokens, and allow seam tokens to sit in the middle.
  4. **Single residual output**: return one layout residual to the DiT block.
- Backward compatibility: keep a v1-compatible fallback path so old checkpoints/configs do not break immediately.

## 6. Train path change plan
- Keep the existing **anchor-target pair** structure.
- Do **not** require:
  - multiple target tiles
  - generated neighbor tiles
  - global context memory
- `ConditionLatentBuilder` should additionally emit token-role information for `known / seam / unknown`.
- `FlowMatchOutpaintLoss` and layout payload assembly should pass the new role metadata into LayoutAttn v2.
- Loss shape and training objective should remain as close as possible to the current baseline.
- Final implementation should expose v2 selection from the existing **training CLI**.

## 7. Inference path change plan
- Keep **one anchor encode per round**.
- Keep per-tile denoise and current memory budget assumptions.
- Per tile, pass:
  - shared anchor layout tokens
  - current tile relative position embedding
  - current tile token-role mask
- Explicitly exclude:
  - full global canvas memory
  - full cross-tile attention
  - generated neighboring tile as attention memory
- Final implementation should expose v2 selection from the existing **inference CLI**.

## 8. Seam synchronization plan
- Keep the current Gaussian merge as the main mechanism.
- Only extend it enough to improve seam stability in overlap regions.
- Scope limit:
  - overlap/seam latent synchronization only
  - no new attention memory bank
  - no neighbor-generated tile reuse as memory
- Practical pass-1 interpretation:
  - merge predicted tile latents back into canvas each step
  - keep known-region reclamp
  - if needed, add only a small seam-focused blending rule around the current Gaussian merge path

## 9. Config flag minimum set
- Add only what is needed for ablation and rollout:
  - `layout_attention: single v2-style path`
  - optional: one seam-sync strength flag if the merge tweak needs tuning
- Do **not** add many sub-feature flags for coarse/fine, QK modulation, role gating, or retrieval variants in pass-1.
- Use the existing train/infer CLI surfaces rather than new script families.

## 10. Validation / smoke test plan
- `validate_layout_stack.py`
  - v1 still passes
  - v2 payload shapes and fallback behavior pass
- `validate_infer_round_engine.py`
  - one anchor encode per round still holds
  - tile-wise inference still holds
  - no global / neighbor memory path appears
- `validate_sample_condition_flow.py`
  - role-mask generation matches token count and mask layout
- Small runtime smoke at implementation time:
  - one train forward/backward from the training CLI
  - one inference round from the inference CLI
- Ralph should treat the following as pass criteria:
  - backward-compatible baseline path preserved
  - new v2 path selectable from CLI
  - no file sprawl beyond the listed areas unless forced by evidence

## 11. Forbidden items and risks

### Forbidden
- No multi-target training redesign
- No generated-neighbor attention memory
- No global canvas memory or full cross-tile attention
- No large upstream rewrite of `SAM / ExplicitLayoutExtractor / LayoutQFormer` in pass-1
- No unnecessary new files when the logic can live in the current layout/outpaint files

### Main risks
- Changing `DiTBlock` from parallel layout fusion to sequential layout fusion may affect checkpoint behavior and validator assumptions.
- Coarse/fine derived from the current fixed token bank may cap gains.
- Seam-sync tuning can help or hurt overlap smoothness if overdone.

## Execution note for Ralph
- Prefer **minimum-diff implementation**.
- Preserve the current baseline path first, then add v2 behind a small compatibility switch.
- If a choice is unclear during implementation, prefer the option that keeps:
  1. existing train sample contract,
  2. tile-wise inference VRAM behavior,
  3. existing CLI surface,
  4. smallest file spread.
