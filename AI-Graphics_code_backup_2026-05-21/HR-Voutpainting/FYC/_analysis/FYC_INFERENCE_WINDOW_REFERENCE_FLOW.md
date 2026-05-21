# FYC Inference Window Reference Flow

## 1. Executive summary

FYC inference is **not** a single full-canvas pass. It is a staged process with:

1. **Round-wise canvas growth** (`get_canvas_size`) from the original input size toward the final target size.
2. **Temporal sliding windows** over the video (`t_length=64`, `t_overlap=16`).
3. **Optional spatial multi-window diffusion** (`multi_diffuse`) inside each outpainting round, using overlapping tiles.
4. **Anchor-conditioned generation** where every target tile/window is conditioned on features extracted from the original known anchor region for that round.
5. **Gaussian-weighted overlap blending** in both temporal and spatial aggregation.

The same 6D relative-position tuple used in training is rebuilt at inference time for each spatial tile.

## 2. Entry points

| Script/function | Purpose | Notes |
| --- | --- | --- |
| `inference_outpainting-dir.py` | Inference without fixed prompt | Can auto-generate prompt via Qwen if needed. |
| `inference_outpainting-dir-with-prompt.py` | Inference with prompt input | Same windowing logic, different prompt handling. |
| `get_canvas_size(...)` in both inference scripts | Decides outpainting rounds and whether spatial multi-diff is needed | Returns per-round canvas sizes. |
| `AnimationPipeline.__call__` | Main inference flow | Builds anchor canvas, mask, temporal windows, round loop. |
| `AnimationPipeline.multi_diffuse(...)` | Spatial tiling over a target canvas/window | Computes tile grid, per-tile relative position, Gaussian blending. |
| `video_mask(...)` | Builds known/unknown region mask | Mask is later resized to latent space and concatenated into U-Net input. |
| `replace_video(...)` | Final boundary smoothing / blending | Gaussian smooth blend at known/generated boundary. |

## 3. Window/reference selection

- **Anchor/reference definition**
  - The original input video is centered inside the current target canvas using symmetric padding from `get_pixel_pad(...)` (`animatediff/pipelines/pipeline_animation_inference.py:393-399`, `553-560`).
  - The centered original region becomes `anchor_pixels_values` (`560`).
  - Anchor features are extracted once per temporal chunk using `_encode_image_prompt_plus(anchor_pixels_values[:, start:end, :], ...)` (`585-599`).

- **Target definition**
  - Global outpainting target sizes per round are computed by `get_canvas_size(input_size, target_size, min_overlap, window_size)` in the inference scripts (`inference_outpainting-dir.py:53-73`).
  - If the current canvas exceeds a single window, `multi_diff_window = [width_tile, height_tile]` triggers tiled inference (`inference_outpainting-dir.py:230-231`, `261-282`).
  - Inside `multi_diffuse(...)`, target tiles are chosen by scanning an overlapping grid in latent space (`animatediff/pipelines/pipeline_animation_inference.py:741-789`).

- **Relative position definition**
  - For tiled inference, relative position is the tile’s top-left offset from the anchor’s top-left, plus anchor and tile sizes:
    - `[input_start_y - anchor_start_y, input_start_x - anchor_start_x, original_h, original_w, tile_h, tile_w]` (`790-791`).

## 4. Spatial relationship encoding

- **What tuple is used**
  - Inference uses the same 6-scalar geometry structure as training:
    - `dy`, `dx`, `anchor_h`, `anchor_w`, `target_h`, `target_w`
  - Non-tiled path uses a fixed tuple:
    - `[0, 0, original_h, original_w, 512, 512]` (`666-678`), effectively saying “target window centered on the same anchor origin with a 512×512 target window.”

- **How it maps into RRE**
  - The tuple is repeated to match classifier-free guidance batch expansion (`677`, `798`).
  - In the released config (`WithAdapter`), U-Net converts the 6 scalars into an adapter-sized embedding and adds it to the resampled anchor tokens (`animatediff/models/unet.py:534-539`).

## 5. Inference flow

1. Load input video and compute desired final `target_size` (`inference_outpainting-dir.py:224-261`).
2. Compute one or more round-wise canvas sizes via `get_canvas_size(...)` (`53-73`, `261-265`).
3. For each outpainting round, call `AnimationPipeline(...)` with the new canvas size (`267-289`).
4. Inside the pipeline:
   1. Encode text prompt(s) for each temporal chunk (`animatediff/pipelines/pipeline_animation_inference.py:480-511`).
   2. Create the enlarged canvas, center the original video inside it, and create a known-region mask (`551-583`).
   3. Extract `anchor_pixels_values` from the centered known region (`560`).
   4. Encode anchor features per temporal chunk into adapter/layout embeddings (`585-599`).
   5. For every diffusion step and every temporal chunk:
      - Build `latents_outpaint = [latents_tile, mask_tile, latents_image_masked_tile]` (`626-631`).
      - Expand batch for text CFG / adapter CFG if enabled (`632-648`).
      - If spatial multi-window is enabled, call `multi_diffuse(...)`; otherwise run one U-Net call on the whole current window (`653-690`).
   6. Aggregate overlapping temporal windows using Gaussian weights (`602-604`, `693-695`).
   7. Decode the final latent video (`705-718`).
   8. Blend generated result back with the known anchor region using `replace_video(...)` (`723-730`).
5. In the outer script, the output of one round becomes the input for the next round (`inference_outpainting-dir.py:298-302`).

## 6. Overlap / stitching / blending

- **Temporal overlap**
  - Temporal chunks use `t_length=64` and `t_overlap=16` (`animatediff/pipelines/pipeline_animation_inference.py:458-459`, `493-500`, `588-595`).
  - `_gaussian_weights(...)` produces temporal blending weights (`402-412`, `602-604`).
  - Chunk results are accumulated into `latents_all` and normalized by `contributors` (`610-611`, `693-695`).

- **Spatial overlap**
  - `multi_diffuse(...)` defaults to overlap equal to one quarter of the tile width/height if not specified (`741-750`).
  - `_gaussian_weights_2d(...)` creates a 2D Gaussian blend mask (`752-753`, `852-867`).
  - Tile outputs are accumulated into `noise_pred_all` and divided by `contributors` (`817-849`).

- **Final boundary smoothing**
  - `replace_video(...)` copies back the known anchor region, then applies Gaussian blur blending near the boundary (`animatediff/utils/util.py:75-111`).
  - `get_boundingbox(...)` is visualization only; it does not affect generation (`114-163`).

## 7. Translation notes for WanCanvas

- **What WanCanvas should copy conceptually**
  - Multi-round canvas expansion rather than a single giant one-shot pass.
  - A stable anchor/reference region carried through all target windows in a round.
  - A 6D relative geometry tuple between anchor and target tile/window.
  - Gaussian overlap blending for tiled inference.
  - Per-window layout conditioning using anchor-derived tokens.

- **What differs because WanCanvas uses Wan DiT instead of U-Net**
  - FYC injects conditioning through U-Net cross-attention blocks and concatenated outpaint inputs (`latents`, `mask`, `masked_latents`).
  - WanCanvas should likely keep the **window scheduling** and **relative-position logic**, but translate the conditioning path to DiT token-space attention rather than U-Net spatial blocks.
  - FYC’s adapter tokens are appended to text states and then split inside `IPCrossAttention`; WanCanvas can use a cleaner dedicated layout cross-attention path.
