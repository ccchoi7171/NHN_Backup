# DiffSynth Wan compatibility notes

## Imported baseline
- The imported UCPE training path appears to target a **Wan2.1 / Wan2.1-style DiffSynth baseline** first.
- The clearest Wan2.1-specific entrypoints are:
  - `src/main.py`
  - `src/cache.py`
  - `scripts/ucpe/set_Wan2.1-T2V-1.3B.sh`
  - `scripts/ucpe/train.sh`
  - `scripts/ucpe/predict.sh`
  - `scripts/ucpe/demo.sh`
  - `scripts/ucpe/inference.py`
- `src/main.py` defaults to:
  - `model_id = "Wan-AI/Wan2.1-T2V-1.3B"`
  - `WanVideoPipeline` from `diffsynth.pipelines.wan_video_panshot`
  - file patterns `models_t5_umt5-xxl-enc-bf16.pth`, `diffusion_pytorch_model*.safetensors`, and `Wan2.1_VAE.pth`
- `src/cache.py` also defaults to `Wan-AI/Wan2.1-T2V-1.3B` and assumes the Wan2.1 VAE naming.
- `scripts/ucpe/set_Wan2.1-T2V-1.3B.sh` hard-codes the Wan2.1 model id plus frame/size defaults (`fps=16`, `height=480`, `width=832`, `num_frames=81`).
- `diffsynth/pipelines/wan_video_panshot.py` defaults its tokenizer config to `Wan-AI/Wan2.1-T2V-1.3B` and redirects common files like `Wan2.1_VAE.pth` and `models_t5_umt5-xxl-enc-bf16.pth` back to Wan2.1-oriented model ids.

## Wan2.2 extension points
The imported DiffSynth snapshot already contains visible Wan2.2-related hooks, even though the UCPE training entrypoint is still Wan2.1-first.

### Existing Wan2.2 hooks observed in the imported snapshot
- `diffsynth/models/wan_video_dit.py`
  - `WanModelStateDictConverter.from_civitai(...)` contains explicit config branches for:
    - `Wan-AI/Wan2.2-TI2V-5B`
    - `Wan-AI/Wan2.2-I2V-A14B`
    - `Wan2.2-Fun-A14B-Control`
    - `Wan2.2-Fun-A14B-Control-Camera`
- `diffsynth/pipelines/wan_video_panshot.py`
  - contains comments/logic for Wan2.2 TI2V image-to-latent handling and S2V-related branches.
- `diffsynth/pipelines/wan_video_new.py`
  - contains similar Wan2.2 TI2V markers and S2V comments.
- `diffsynth/trainers/utils.py`
  - includes CLI help text mentioning mixed-model timestep boundaries such as `Wan-AI/Wan2.2-I2V-A14B`.

### Likely model-profile extension points
Before trying Wan2.2 or Wan2.2-TI2V-5B through the imported UCPE training path, selection should be parameterized at these layers:

1. **Training entrypoint model profile**
   - `src/main.py`
   - `src/cache.py`
   - should receive a `wan_model_profile` (or equivalent) instead of defaulting directly to a single Wan2.1 model id.

2. **Pipeline class selection**
   - `diffsynth.pipelines.wan_video_panshot.WanVideoPipeline`
   - `diffsynth.pipelines.wan_video_new.WanVideoPipeline`
   - possibly `diffsynth.pipelines.wan_video.WanVideoPipeline`
   - The right pipeline class should be chosen by profile rather than assumed globally.

3. **ModelConfig / checkpoint-origin selection**
   - `ModelConfig(model_id=..., origin_file_pattern=...)` entries in `src/main.py`, `src/cache.py`, and `scripts/ucpe/inference.py`
   - These should vary by profile rather than always using Wan2.1 file names.

4. **Transformer/hash-config compatibility**
   - `diffsynth/models/wan_video_dit.py`
   - The selected Wan2.x checkpoint must map to a known hash/config branch with matching `in_dim`, `out_dim`, `patch_size`, `num_layers`, and control-adapter requirements.

5. **Embedding / VAE behavior flags**
   - In `wan_video_dit.py`, some Wan2.2 branches change assumptions such as:
     - `require_clip_embedding`
     - `require_vae_embedding`
     - `fuse_vae_embedding_in_latents`
     - `seperated_timestep`
   - These must match the chosen pipeline and training forward path.

6. **Script-level defaults**
   - `scripts/ucpe/set_Wan2.1-T2V-1.3B.sh`
   - `scripts/ucpe/train.sh`
   - `scripts/ucpe/predict.sh`
   - `scripts/ucpe/demo.sh`
   - These should eventually dispatch through a model-profile config rather than a single fixed shell preset.

### What must be checked before using Wan2.2 or Wan2.2-TI2V-5B
- Confirm the target Wan2.2 checkpoint is recognized by `WanModelStateDictConverter` and resolves to the expected hash/config block.
- Confirm the chosen pipeline class is the right one for the target mode (T2V vs TI2V vs S2V-related flow).
- Confirm file-pattern assumptions do not incorrectly redirect shared components back to Wan2.1-only defaults.
- Confirm `src/main.py` training-loss path still matches the selected model's latent/input/output dimensions.
- Confirm TI2V image-input logic aligns with the target model's `fuse_vae_embedding_in_latents` / embedding requirements.
- Confirm VAE/output scaling and frame/size defaults are still valid for the chosen Wan2.2 model.

### Does this imported snapshot already contain Wan2.2 hooks?
Yes.

Search hits were present in at least these files:
- `diffsynth/models/wan_video_dit.py`
- `diffsynth/pipelines/wan_video_panshot.py`
- `diffsynth/pipelines/wan_video_new.py`
- `diffsynth/trainers/utils.py`

This means the imported DiffSynth layer is **not purely Wan2.1-only**, even though the UCPE app-layer defaults remain Wan2.1-first.

## Do not hard-code
Avoid hard-coding these items in the next integration step:

- model ids such as:
  - `Wan-AI/Wan2.1-T2V-1.3B`
  - `Wan-AI/Wan2.2-TI2V-5B`
- checkpoint file patterns such as:
  - `Wan2.1_VAE.pth`
  - `models_t5_umt5-xxl-enc-bf16.pth`
  - `diffusion_pytorch_model*.safetensors`
- training/inference checkpoint paths such as:
  - `models/train/Wan2.1-T2V-1.3B_full-1gpu/epoch-2.safetensors`
- shell preset dimensions / frame counts:
  - `fps`
  - `height`
  - `width`
  - `num_frames`
- pipeline defaults embedded in:
  - `src/main.py`
  - `src/cache.py`
  - `scripts/ucpe/*.sh`
  - `scripts/ucpe/inference.py`
- redirect rules in:
  - `diffsynth/pipelines/wan_video_panshot.py`
  - `diffsynth/pipelines/wan_video_new.py`
- hash-derived architectural values in `diffsynth/models/wan_video_dit.py`:
  - `patch_size`
  - `in_dim`
  - `out_dim`
  - `num_heads`
  - `num_layers`
  - control-adapter flags

## Next task recommendation
Add a clean `wan_model_profile` layer that is consumed by both the UCPE app-level code and the imported DiffSynth loader path.

Recommended profile fields:
- `profile_name`
- `model_id`
- `pipeline_class`
- `tokenizer_model_id`
- `model_configs` / origin file patterns
- `fps`, `height`, `width`, `num_frames`
- `requires_input_image`
- `require_clip_embedding`
- `require_vae_embedding`
- `fuse_vae_embedding_in_latents`
- `checkpoint_loading_mode`
- `notes`

Start with:
- `wan2_1_ucpe_baseline`
- `wan2_2_ti2v_5b`

Then refactor `src/main.py`, `src/cache.py`, and `scripts/ucpe/*.sh` to consume that profile without changing the layout-adapter architecture yet.
