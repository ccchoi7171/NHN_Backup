# Training Pipeline

## 1. 목표

Wan2.1 backbone은 freeze하고, 새로 추가한 `Anchor-Attn`과 `Global-LF-Attn`만 adapter-only 방식으로 학습한다.

LoRA는 사용하지 않는다.

## 2. Dataset

```text
Train folder:
/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/dataset/train

Validation folder:
/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/dataset/validation

Test folder:
/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/dataset/test

Train CSV:
/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/dataset/train.csv

Validation CSV:
/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/dataset/validation.csv

Test CSV:
/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/dataset/test.csv
```

## 3. 한 sample의 구성

```text
1. target noisy latent
2. masked target latent
3. binary mask
4. anchor tokens
5. global LF tokens / LF canvas
6. target-anchor position information
7. target-global position information
8. caption / text tokens
```

## 4. Global canvas 좌표계

학습 video는 최종 좌표계로 맞춘다.

```text
Final train canvas: 1920×1088
```

원본이 1920×1080이면 1088로 padding 또는 resize/crop한다.

## 5. Anchor / Target sampling

### Anchor crop

```text
anchor_width  ∈ [512, 1080]
anchor_height ∈ [512, 1080]
```

anchor는 GT video의 동일 temporal clip에서 crop한다. spatial 좌표는 full canvas 기준으로 저장한다.

### Target crop

```text
target_width = 512
target_height = 512
direction ∈ {left, right, top, bottom}
min target-anchor overlap = 128px
```

각 direction이 dataset 전체에서 고르게 나오도록 direction bucket balancing을 넣는다.

### Known / Unknown mask

```text
known = target ∩ anchor
unknown = target - known

binary mask:
known pixel = 1
unknown pixel = 0
```

## 6. Target DiT main input

```text
target_gt_video
→ Wan VAE encode
→ target_gt_latent

noise ε sampling
timestep t sampling
noisy_target_latent = add_noise(target_gt_latent, ε, t)

masked_target_latent = target_gt_latent * known_mask
binary_mask_latent = downsample(mask to latent resolution)
```

DiT main stream에는 `noisy_target_latent`, `masked_target_latent`, `binary_mask_latent`가 기존 구현의 input format에 맞게 들어간다.

## 7. 학습용 Global LF 생성

학습 LF는 추론 LF와 같은 분포가 되도록 만든다.

```text
GT 1920×1088
→ virtual VACE resolution 832×480
→ 1920×1088 coordinate projection
→ strong high-frequency removal
→ dense 1920×1088 global LF canvas
```

LF 후보:

```text
resize_only:
  scale=832:480:flags=bicubic,
  scale=1920:1088:flags=bicubic

gaussian_sigma20:
  scale=832:480:flags=bicubic,
  scale=1920:1088:flags=bicubic,
  gblur=sigma=20

gaussian_sigma40:
  scale=832:480:flags=bicubic,
  scale=1920:1088:flags=bicubic,
  gblur=sigma=40

downup_240x136:
  scale=832:480:flags=bicubic,
  scale=240:136:flags=area,
  scale=1920:1088:flags=bicubic

downup_120x68:
  scale=832:480:flags=bicubic,
  scale=120:68:flags=area,
  scale=1920:1088:flags=bicubic

downup_60x34:
  scale=832:480:flags=bicubic,
  scale=60:34:flags=area,
  scale=1920:1088:flags=bicubic
```

기본 후보는 `gaussian_sigma40` 또는 `downup_60x34`이다.

## 8. Global LF의 의미

Global LF는 정답지가 아니다.

```text
남아야 하는 것:
- 전체 색감
- 큰 물체 위치
- 배경 방향성
- coarse motion
- canvas-level layout

사라져야 하는 것:
- sharp edge
- texture
- small object detail
- VACE artifact
- target의 세부 구조
```

금지:

```text
- global LF와 target GT 사이 direct L1/L2 loss
- LF를 target input에 직접 concat해 pseudo-GT처럼 사용하는 구조
```

## 9. Encoders

### Global LF encoder

```text
global_lf_video
→ Wan VAE encode or lightweight LF encoder
→ token projection
→ global_lf_tokens
```

Wan VAE는 freeze한다. projection/resampler는 trainable이다.

### Anchor encoder

```text
anchor_video
→ Wan VAE encode
→ anchor latent feature
→ anchor token projection / resampler
→ anchor_tokens
```

SAM은 사용하지 않는다.

## 10. Text

Text Cross-Attn은 frozen이다. LoRA를 넣지 않는다.

```text
Text encoder: frozen
Text Cross-Attn: frozen
Prompt dropout: 70~90% null prompt 권장
```

## 11. Loss

기본 diffusion loss는 target unknown 영역 중심으로 계산한다.

```text
loss = MSE(pred_noise, true_noise) weighted by loss_mask
loss_mask = unknown region

unknown weight = 1.0
known weight = 0.0 or small value
```

Global LF reconstruction loss는 사용하지 않는다.

## 12. Train CLI

`train.py` 필수 기능:

```text
--train_csv
--val_csv
--dataset_base_path
--pretrained_wan_path
--output_dir
--batch_size 8
--num_workers
--lr
--max_steps
--save_interval
--resume_from_checkpoint
--use_wandb
--wandb_project
--wandb_run_name
--canvas_layers 10,15,20,25
--lf_mode gaussian_sigma40
--prompt_dropout 0.8
```

## 13. WandB

추천 log:

```text
train/loss
train/loss_unknown
train/lr
train/grad_norm
sample/anchor_w
sample/anchor_h
sample/target_direction
sample/overlap_w
sample/overlap_h
sample/lf_mode
adapter/gamma_anchor
adapter/gamma_lf
```

## 14. Smoke test

```text
smoke:
num_gpus = 1 or 2
batch_per_gpu = 1 or 2
steps = 10~30
```

Smoke test용 임시 코드는 최종 리팩토링에서 제거한다.
