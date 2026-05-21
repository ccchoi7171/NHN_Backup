# FYC LE / RRE / Layout Attention Codepath

## 1. Executive summary

The repository does **not** literally use the names “Layout Encoder”, “Relative Region Embedding”, or “Layout Attention” in code. The closest implementation is:

- **Layout Encoder (LE)**: anchor-video feature extraction through `_encode_image_prompt_plus(...)`, optional `TemporalProjection`, and `Resampler`.
- **Relative Region Embedding (RRE)**: the 6D relative geometry tuple encoded by `Timesteps` + `TimestepEmbedding`.
- **LE + RRE fusion**: in the released configs (`use_relative_postions: "WithAdapter"`), fusion is **addition**: `ip_tokens = ip_tokens + add_cond_emb`.
- **Layout Attention**: `IPCrossAttention`, which runs normal text cross-attention plus a second attention pass over the fused adapter/layout tokens and adds the result back into the block output.

A key detail is that FYC does **not** perform one unified cross-attention over text+layout tokens. Instead, `IPCrossAttention` splits the appended adapter tokens back out, computes a separate attention using the same query, and adds that adapter result to the text-attention result.

## 2. Files of interest

| Purpose | File | Main class/function | Notes |
| --- | --- | --- | --- |
| Config enables RRE + adapter path | `train_outpainting-SAM.yaml` | `unet_additional_kwargs.use_relative_postions` | Released config uses `"WithAdapter"` and `num_tokens: 64`. |
| Anchor/layout feature extraction | `animatediff/pipelines/pipeline_animation_inference.py` | `_encode_image_prompt_plus` | Extracts CLIP or SAM features from anchor frames. |
| UNet integration point | `animatediff/models/unet.py` | `UNet3DConditionModel.forward` | Builds IP/layout tokens, injects RRE, appends tokens to encoder states. |
| Relative-region token projection | `animatediff/models/resampler.py` | `Resampler.forward` | Supports `QuerySum` / `QueryToken` RRE injection modes. |
| Optional temporal compression before tokenization | `animatediff/models/resampler.py` | `TemporalProjection.forward` | Converts framewise anchor features into a temporally processed sequence. |
| Layout-attention equivalent | `animatediff/models/attention.py` | `IPCrossAttention.forward` | Separate adapter attention branch using fused IP/layout tokens. |
| Block-level placement | `animatediff/models/attention.py` | `BasicTransformerBlock` | Uses `IPCrossAttention` as `attn2` when enabled. |
| U-Net block wiring | `animatediff/models/unet_blocks.py` | `CrossAttnDownBlock3D`, `UNetMidBlock3DCrossAttn`, `CrossAttnUpBlock3D` | Only cross-attn blocks receive the module. |
| Relative geometry source (training) | `animatediff/utils/video_mask.py` | `get_anchor_target` | Produces the 6D tuple `[dy, dx, ah, aw, th, tw]`. |
| Relative geometry source (inference) | `animatediff/pipelines/pipeline_animation_inference.py` | `__call__`, `multi_diffuse` | Builds the same tuple from anchor center and tile/window offsets. |

## 3. Layout Encoder

- **Input**
  - Anchor clip / anchor frames from the known source region.
  - In inference: `anchor_pixels_values` from the centered original video on the current canvas (`animatediff/pipelines/pipeline_animation_inference.py:553-560`, `585-599`).
  - In training: `anchor_pixels_values` from `get_anchor_target(...)` (`train.py:559-610`, `animatediff/utils/video_mask.py:71-147`).

- **Output**
  - Raw anchor features:
    - CLIP path: hidden states from the vision encoder.
    - SAM path: per-frame spatial features rearranged to `[F, HW, C]`, then stacked to `[1, F, HW, C]` (`animatediff/pipelines/pipeline_animation_inference.py:368-386`).
  - Processed layout tokens:
    - `TemporalProjection` converts `[B, F, D, C]` into a temporally mixed sequence (`animatediff/models/resampler.py:194-266`).
    - `Resampler` converts the sequence into `num_queries` adapter tokens (`animatediff/models/resampler.py:83-160`).

- **Tensor shape if inferable**
  - `_encode_image_prompt_plus` with SAM returns `image_embeds` shaped like `[1, F, HW, C]` (`animatediff/pipelines/pipeline_animation_inference.py:383-386`).
  - Released config sets `image_hidden_size: 256`, `num_tokens: 64`, `image_cross_attention_dim: 1024`, so the resampled adapter/layout token bank is approximately `[B, 64, 1024]` after `Resampler` (`train_outpainting-SAM.yaml:19-25`, `animatediff/models/unet.py:161-170`).

- **Core operation**
  - Extract anchor-frame features.
  - Optionally run temporal self-attention/compression over those features (`TemporalProjection`).
  - Flatten to a long sequence and resample into a fixed number of learnable adapter/layout tokens via `Resampler`.

## 4. Relative Region Embedding

- **Input tuple**
  - Training tuple from `get_anchor_target(...)`:
    - `[target_center_y - anchor_center_y, target_center_x - anchor_center_x, anchor_h, anchor_w, target_h, target_w]`
    - Exact construction: `animatediff/utils/video_mask.py:144-145`.
  - Inference tile tuple from `multi_diffuse(...)`:
    - `[tile_start_y - anchor_start_y, tile_start_x - anchor_start_x, original_h, original_w, tile_h, tile_w]`
    - Exact construction: `animatediff/pipelines/pipeline_animation_inference.py:790-791`.

- **Normalization / embedding method**
  - The 6 scalars are individually passed through `Timesteps(...)`, flattened, then passed to `TimestepEmbedding(...)` (`animatediff/models/unet.py:125-139`, `489-494`, `526-538`).
  - Depending on mode:
    - `WithTime` -> added into time embedding.
    - `WithAdapter` -> produces a token/channel-sized bias for adapter tokens.
    - `Query*` -> injected into the Resampler query latents.

- **Output shape if inferable**
  - Released config uses `WithAdapter`, so the embedding is projected to `image_cross_attention_dim` and unsqueezed to `[B, 1, image_cross_attention_dim]` before fusion (`animatediff/models/unet.py:534-539`).

## 5. LE + RRE fusion

- **Exact file/function**
  - Released config path: `animatediff/models/unet.py`, `UNet3DConditionModel.forward`, lines `534-539`.
  - Alternative query-side paths: `animatediff/models/resampler.py`, `Resampler.forward`, lines `140-144`.

- **Whether it is add, concat, or another fusion**
  - **Released config (`WithAdapter`)**: **add**
    - `ip_tokens = ip_tokens + add_cond_emb`
  - Alternative unused modes supported by code:
    - `QuerySum`: add RRE to Resampler latents before attention.
    - `QueryToken`: concatenate RRE as extra query token.

- **Tensor shape before/after fusion**
  - Before fusion in released config:
    - `ip_tokens`: approximately `[B, 64, 1024]`
    - `add_cond_emb.unsqueeze(1)`: `[B, 1, 1024]`
  - After fusion:
    - broadcast add -> `[B, 64, 1024]`

## 6. Layout Attention

- **Exact file/function/class**
  - Core module: `animatediff/models/attention.py`, `IPCrossAttention.forward` (`62-149`).
  - Block wrapper: `animatediff/models/attention.py`, `BasicTransformerBlock` creates `self.attn2 = IPCrossAttention(...)` when `use_ip_plus_cross_attention=True` (`369-382`).

- **Q source**
  - Query comes from the current U-Net hidden states after block norm:
    - `query = self.to_q(hidden_states)` inside `IPCrossAttention.forward` (`78-80`).

- **K source**
  - Text branch: `self.to_k(encoder_hidden_states)` (`96-101`).
  - Layout branch: `self.to_k_ip(ip_hidden_states)` (`122-125`).

- **V source**
  - Text branch: `self.to_v(encoder_hidden_states)` (`96-101`).
  - Layout branch: `self.to_v_ip(ip_hidden_states)` (`122-125`).

- **Where the fused layout token enters**
  - Fused `ip_tokens` are appended to text encoder states in `UNet3DConditionModel.forward`:
    - `encoder_hidden_states = torch.cat([encoder_hidden_states, ip_tokens], dim=1)` (`animatediff/models/unet.py:540-545`).
  - `IPCrossAttention.forward` then splits the tail tokens back out:
    - `encoder_hidden_states, ip_hidden_states = encoder_hidden_states[:, :end_pos, :], encoder_hidden_states[:, end_pos:, :]` (`animatediff/models/attention.py:68-71`).

- **Which blocks receive this module**
  - `IPCrossAttention` is only used in `Transformer3DModel` instances created inside:
    - `CrossAttnDownBlock3D` (`animatediff/models/unet_blocks.py:345-457`)
    - `UNetMidBlock3DCrossAttn` (`animatediff/models/unet_blocks.py:201-316`)
    - `CrossAttnUpBlock3D` (`animatediff/models/unet_blocks.py:600-757`)
  - U-Net config selects:
    - Down path: 3 cross-attn blocks + 1 plain `DownBlock3D` (`animatediff/models/unet.py:50-55`, `616-621`)
    - Mid path: 1 cross-attn mid block (`animatediff/models/unet.py:56`, `229-260`)
    - Up path: 1 plain `UpBlock3D` + 3 cross-attn up blocks (`animatediff/models/unet.py:57-62`, `622-627`)

- **Inserted in all blocks or selected blocks?**
  - **Selected blocks only**, not all blocks.
  - It appears in every **cross-attention U-Net block**, but not in the pure non-cross-attention down/up blocks.

## 7. Notes for WanCanvas translation

- **What can be reused conceptually**
  - Encode the anchor/reference crop into a small fixed token bank.
  - Encode a 6D relative geometry tuple between anchor and target window.
  - Fuse geometry into layout tokens before cross-attention.
  - Use current latent/video tokens as **Q** and fused layout tokens as **K,V**.

- **What should not be copied directly**
  - The Stable-Diffusion/AnimateDiff U-Net block structure.
  - The IP-Adapter-specific “text attention + separate adapter attention + add outputs” implementation detail.
  - SAM/CLIP feature-extractor assumptions and hard-coded token counts from this repo.

- **What maps to Wan DiT Layout Cross-Attn**
  - FYC `IPCrossAttention` is the closest conceptual ancestor, but WanCanvas should likely simplify it into an explicit layout cross-attention module:
    - `Q = current Wan tokens`
    - `K,V = L_fused`
  - FYC’s `WithAdapter` path is the cleanest conceptual match because it explicitly forms `L_fused = LE + RRE` before attention.
