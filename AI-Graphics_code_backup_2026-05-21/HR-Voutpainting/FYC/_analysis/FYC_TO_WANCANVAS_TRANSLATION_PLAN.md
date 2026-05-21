# FYC to WanCanvas Translation Plan

## 1. What FYC provides

- **Layout Encoder idea**
  - Extract anchor/reference-region features and compress them into a fixed token bank.
  - In code, this is the `_encode_image_prompt_plus(...)` -> `TemporalProjection` -> `Resampler` path.

- **Relative Region Embedding idea**
  - Represent anchor/target geometry with a compact 6D tuple:
    - `dy, dx, anchor_h, anchor_w, target_h, target_w`
  - Embed it with sinusoidal/timestep-style projections plus an MLP.

- **LE + RRE fusion idea**
  - Fuse geometry with layout/reference tokens before cross-attention.
  - In the released FYC config, fusion is direct token-wise addition (`WithAdapter`).

- **Layout Attention idea**
  - Use current generative features as queries and layout/reference tokens as conditioning memory.
  - In FYC, this appears as the adapter branch inside `IPCrossAttention`.

- **Window reference strategy**
  - Keep a fixed anchor/reference region per round.
  - Generate target windows/tiles relative to that anchor.
  - Blend overlapping windows with Gaussian weighting.

## 2. What WanCanvas should not copy directly

- **U-Net-specific modules**
  - `CrossAttnDownBlock3D`, `UNetMidBlock3DCrossAttn`, `CrossAttnUpBlock3D`, and IP-Adapter-specific attention plumbing are tied to AnimateDiff/Stable Diffusion U-Net structure.

- **Any dependency-heavy or checkpoint-specific code**
  - SAM feature extraction, CLIP/SAM preprocessing, Qwen prompt generation, and repo-specific weight loading are all implementation baggage, not the core idea.

- **Any training/runtime assumptions incompatible with Wan DiT**
  - Concatenating mask + masked latents into U-Net image channels.
  - Appending layout tokens onto text tokens and then splitting them back out inside `IPCrossAttention`.
  - Hard-coded token counts or feature widths from this repo.

## 3. Proposed WanCanvas mapping

FYC U-Net Layout Attention  
→ Wan DiT Sequential Layout Cross-Attn

LLE(anchor) + RRE(anchor,target)  
→ L_fused

Layout Cross-Attn:  
Q = current video tokens  
K,V = L_fused

Practical interpretation:

- Replace FYC’s IP-Adapter-style branch with an explicit DiT-side layout cross-attention module.
- Preserve the 6D relative geometry tuple because it is the cleanest transferable abstraction in the repo.
- Start from the FYC `WithAdapter` path, because it already computes a fused layout token bank before attention.

## 4. Recommended first implementation target

- Add standalone `LayoutCrossAttention` module.
- Add `L_fused` builder.
- Insert after Self-Attn and before Text Cross-Attn in selected Wan DiT blocks.
- Freeze Wan backbone.
- Train only Layout Cross-Attn + RRE MLP + lightweight LLE projection.

Additional implementation note:

- FYC suggests using a **small fixed number of reference/layout tokens** rather than dense full-window features.
- A minimal WanCanvas first pass can ignore FYC’s split text/adapter attention trick and instead use a dedicated layout-attention layer.

## 5. Open questions

- Which Wan blocks should receive Layout Cross-Attn?
- How many layout tokens are needed?
- Should LLE be frozen or trained?
- Should RRE be added or used as gate/bias?
