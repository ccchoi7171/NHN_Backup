# SAM backend decision for the Wan outpaint layout branch

## Current decision

The current public layout branch keeps **original Meta Segment Anything (SAM)** as the frozen
framewise dense image feature extractor.

This is an intentional choice for the present `anchor_video -> dense image embedding ->
layout extraction -> QFormer -> RRE -> LayoutAttn` contract.

## Why the repo does **not** switch to SAM 2 by default today

### 1. The current use case is *framewise dense image embedding*, not promptable segmentation

The layout path only consumes frozen per-frame image embeddings and never uses predicted masks.
Officially, both stacks expose an image-predictor path with `get_image_embedding()` that returns
the base image embedding tensor:

- SAM predictor API: <https://github.com/facebookresearch/segment-anything/blob/main/segment_anything/predictor.py>
- SAM 2 image predictor API: <https://github.com/facebookresearch/sam2/blob/main/sam2/sam2_image_predictor.py>

### 2. Official sources do **not** establish that SAM 2 yields better frozen embeddings for this use

The public SAM 2 materials claim improvements for segmentation/video tracking behavior, but they
do not provide an official benchmark or guarantee that the *frozen image embeddings alone* are
better downstream dense descriptors for the Wan layout branch.

Meta's SAM 2 page also states that when SAM 2 is applied to images, its memory module is empty
and it behaves like SAM. For this repository's strictly framewise embedding contract, that weakens
the case for a mandatory backend replacement.

- Meta SAM 2 page: <https://ai.meta.com/research/sam2/>
- SAM 2 README / install notes: <https://github.com/facebookresearch/sam2>

### 3. SAM 2 adds meaningful operational cost

Compared with original SAM, SAM 2 adds:

- stricter install/runtime requirements (`python>=3.10`, `torch>=2.5.1`)
- in this repository's likely local-checkpoint integration path, checkpoint **plus matching YAML
  config** management
- a heavier package/runtime surface (Hydra config path, optional CUDA extension build)

Those costs are justified only when the repository has evidence that SAM 2 materially improves
this exact feature-extraction path.

## When to revisit this decision

Introduce a dedicated **SAM 2 backend adapter** only if at least one of the following is true:

1. An ablation on this repository shows better outpaint quality from SAM 2 framewise embeddings.
2. The implementation begins to use SAM 2-only image features (for example, high-resolution
   feature maps) rather than the current base embedding contract.
3. The layout branch is redesigned to exploit SAM 2's video-aware machinery instead of treating
   frames independently.

## Implementation note

If SAM 2 is explored later, add it as a **separate backend** behind the layout feature provider
seam rather than replacing the current SAM path by checkpoint name alone.
