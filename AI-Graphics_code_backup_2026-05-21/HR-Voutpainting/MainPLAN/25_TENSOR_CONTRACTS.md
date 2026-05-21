# Tensor Contracts

## 1. 목적

이 문서는 MainPLAN 전체에서 가장 중요한 **shape / dtype / semantic 계약**을 한곳에 모은다.

구현자는 이 문서만 읽어도 아래 질문에 답할 수 있어야 한다.

1. pixel video tensor order는 무엇인가?
2. Wan2.1-T2V-1.3B 기준 latent shape는 정확히 무엇인가?
3. `condition_mask`와 `loss_mask` semantics는 무엇인가?
4. token-wise timestep map은 어떤 shape이고 어떤 순서로 flatten 되는가?
5. `layout_dit_input` 안에 어떤 tensor가 들어가는가?

---

## 2. canonical tensor order

v1 canonical tensor order는 아래로 고정한다.

| 단계 | canonical order |
| --- | --- |
| loader raw video | `list[PIL.Image]`, length = T |
| pixel tensorized video | `[B, C, T, H, W]` |
| latent video | `[B, C_lat, T_lat, H_lat, W_lat]` |
| DiT token sequence | `[B, N_tokens, C_dit]` |

### 이유
- `pipe.preprocess_video()`가 `[B, C, T, H, W]` 를 만든다.
- `Wan VAE`는 `[B, C, T, H, W] -> [B, C_lat, T_lat, H_lat, W_lat]` 흐름으로 쓰는 게 자연스럽다.
- `WanModel.patchify()` 뒤에는 `rearrange('b c f h w -> b (f h w) c')` 순서가 사용된다.

---

## 3. Wan2.1-T2V-1.3B 기준 기본 상수

- spatial target / tile / training window: **512×512**

코드 근거:
- `model_configs.py`:
  - `in_dim=16`, `out_dim=16`, `dim=1536`, `num_heads=12`, `num_layers=30`, `patch_size=[1,2,2]`
- `WanVideoVAE`:
  - `z_dim=16`, `upsampling_factor=8`
- `WanVideoUnit_NoiseInitializer`:
  - latent time length `((num_frames - 1) // 4 + 1)`

### v1 default clip
- `T = 81`
- `H = 512`
- `W = 512`

### latent shape derivation
- `T_lat = (81 - 1) // 4 + 1 = 21`
- `H_lat = 512 // 8 = 64`
- `W_lat = 512 // 8 = 64`

### token grid derivation
`patch_size = [1, 2, 2]` 이므로:
- `F_tok = 21`
- `H_tok = 64 // 2 = 32`
- `W_tok = 64 // 2 = 32`
- `N_tokens = 21 × 32 × 32 = 21504`

### spatial alignment rule
- latent 1 pixel = image 8 pixel
- token 1 cell = latent 2×2 = image **16×16 pixel**

따라서 window / overlap / padding / tile boundary는 **16 pixel 정렬**이 필요하다.

## 4. pixel-space tensor 계약

## 4.1 `target_video`
- shape: `[B, 3, 81, 512, 512]`
- dtype: `float32` or pipeline float dtype before VAE
- value range: `[-1, 1]`
- 의미: diffusion GT target

## 4.2 `anchor_video`
- shape: `[B, 3, 81, 512, 512]` (v1 fixed encoder size)
- dtype: same as `target_video`
- value range: `[-1, 1]`
- 의미: LayoutEncoderV1 입력
- 주의: **이 shape는 LE 입력용 normalize size일 뿐, 실제 anchor 원래 크기 정보는 아니다.** 실제 크기는 `relative_position`이 보존한다.

## 4.3 `condition_video`
- shape: `[B, 3, 81, 512, 512]`
- dtype: same as `target_video`
- value range: `[-1, 1]`
- 의미: target canvas에서 known overlap만 남긴 conditioning video
- training 생성식:

```python
condition_video = target_video * condition_mask_video
```

## 4.4 `condition_mask_video`
- shape: `[B, 1, 81, 512, 512]`
- dtype: float32/bfloat16
- value: `{0, 1}`
- semantics: `1 = known`, `0 = unknown`

## 4.5 `loss_mask_video`
- shape: `[B, 1, 81, 512, 512]`
- value: `{0, 1}`
- semantics: `1 = unknown`, `0 = known`
- 생성식:

```python
loss_mask_video = 1 - condition_mask_video
```

---

## 5. latent-space tensor 계약

## 5.1 `target_latents`
- shape: `[B, 16, 21, 64, 64]`
- 의미: VAE encode된 GT target

## 5.2 `condition_latents`
- shape: `[B, 16, 21, 64, 64]`
- 의미: known overlap만 남긴 conditioning latent

### 권장 생성 순서

```python
condition_latents = VAE(condition_video)
condition_latents = condition_latents * condition_mask_latents
```

두 번째 masking을 다시 하는 이유:
- pixel-space zero padding이 VAE encode 뒤에 bleed 될 수 있으므로
- latent-space에서 known 영역만 다시 hard mask 해 주는 편이 안전하다.

## 5.3 `condition_mask_latents`
- shape: `[B, 1, 21, 64, 64]`
- value: `{0, 1}`
- semantics: `1 = known`, `0 = unknown`

### v1 simplification
v1에서는 spatial geometry가 모든 frame에서 동일하므로,
- pixel mask 한 장을 latent spatial size로 downsample 한 뒤
- latent time length `21` 으로 repeat 하면 된다.

즉 v1은 복잡한 temporal mask compression을 하지 않는다.

## 5.4 `unknown_mask_latents`
- shape: `[B, 1, 21, 64, 64]`
- value: `{0, 1}`
- 생성식:

```python
unknown_mask_latents = 1 - condition_mask_latents
```

## 5.5 `model_latents` (diffusion input)

학습 timestep `t` 에 대해:

```python
noise = torch.randn_like(target_latents)
noisy_target = scheduler.add_noise(target_latents, noise, t)
model_latents = condition_mask_latents * condition_latents + unknown_mask_latents * noisy_target
```

이 tensor가 `model_fn_wan_video_outpaint()` 로 들어가는 실제 latent input이다.

---

## 6. token-space tensor 계약

## 6.1 `x_tokens`
`patchify` 후 token sequence:
- shape: `[B, 21504, 1536]`

이 값은 내부적으로
- latent grid `[B, 1536, 21, 32, 32]`
를
- `rearrange('b c f h w -> b (f h w) c')`
로 flatten 한 결과다.

### flatten order (중요)
토큰 순서는:
1. `f` major
2. within each frame, `h`
3. within each row, `w`

즉 timestep map이나 token mask를 flatten 할 때도 **정확히 같은 순서**를 따라야 한다.

---

## 6.2 `condition_mask_tokens`
- pre-flatten shape: `[B, 21, 32, 32]`
- flattened shape: `[B, 21504]`
- semantics: token 단위 known/unknown mask

### 생성 규칙
`condition_mask_latents` 가 `[B, 1, 21, 64, 64]` 이므로,
spatial `2×2` latent patch를 token 1개로 보게 된다.

권장 생성:
1. latent mask를 `reshape/avg_pool/max_pool` 해서 `[B, 21, 32, 32]` 로 줄임
2. v1은 window 경계가 16px grid에 맞기 때문에 mixed token이 거의 없어야 함
3. 따라서 nearest/area/avg 중 하나를 써도 결과가 대부분 binary로 떨어져야 함

### 구현 주의
mixed token이 생긴다면 sample/window alignment가 잘못된 것이다.

## 6.3 `token_timestep_map`
- shape: `[B, 21504]`
- dtype: same floating dtype as scheduler timestep embedding input

### semantics
- known token → timestep `0`
- unknown token → current scalar timestep `t`

개념식:

```python
token_timestep_map = unknown_mask_tokens * t
```

where:
- `unknown_mask_tokens = 1 - condition_mask_tokens`

---

## 7. batch-aware timestep embedding 계약

이 항목은 구현 시 매우 중요하다.

### stock Wan path의 한계
`wan_video.py::model_fn_wan_video()` 의 separated timestep 처리는 기본적으로 **1D position tensor** 를 가정한다.
즉 batch마다 다른 token map을 직접 지원하지 않는다.

### outpaint v1에서 필요한 것
outpaint v1은 batch마다 mask가 다를 수 있으므로,
**`token_timestep_map: [B, N_tokens]`** 를 직접 지원해야 한다.

### 권장 처리

```python
# token_timestep_map: [B, N]
pos = token_timestep_map.reshape(-1)
t = sinusoidal_embedding_1d(freq_dim, pos)      # [B*N, freq_dim]
t = time_embedding(t).reshape(B, N, dim)        # [B, N, dim]
t_mod = time_projection(t).reshape(B, N, 6, dim)
```

그 뒤 `DiTBlock.forward()` 는 이미 `len(t_mod.shape) == 4` 경로를 처리할 수 있다.

즉 v1 outpaint 구현은 **custom model_fn** 이 필요하다.

---

## 8. layout 관련 tensor 계약

## 8.1 `relative_position`
- shape: `[B, 6]`
- order: `[dy, dx, anchor_h, anchor_w, target_h, target_w]`
- 좌표계: **target-local pixel coordinates**

## 8.2 `relative_position_emb`
- shape: `[B, 1, 1536]`
- 역할: RRE 6D를 DiT dim으로 올린 geometry embedding

## 8.3 `layout_tokens`
- shape: `[B, N_layout, 1536]`
- v1 default: `N_layout = 64`
- 역할: LayoutEncoderV1이 anchor_video에서 뽑은 token bank

## 8.4 `layout_dit_input`
최종 스키마:

| key | shape | 의미 |
| --- | --- | --- |
| `layout_tokens` | `[B, 64, 1536]` | anchor-derived token bank |
| `relative_position` | `[B, 6]` | raw 6D geometry |
| `relative_position_emb` | `[B, 1, 1536]` | fused geometry embedding |
| `condition_mask_tokens` | `[B, 21504]` | token-wise known/unknown map |
| `meta` | dict | debug info |

---

## 9. training target와 masked loss 계약

scheduler timestep `t` 에 대해:

```python
training_target = scheduler.training_target(target_latents, noise, t)
loss_map = (noise_pred - training_target) ** 2
loss = (loss_map * unknown_mask_latents).sum() / unknown_mask_latents.sum().clamp_min(1)
```

### 의미
- known region은 model input에서 hard-conditioned
- unknown region만 학습 대상
- 필요하면 v1.5에서 seam boundary weighting 추가

---

## 10. 이 문서에서 구현자가 절대 헷갈리면 안 되는 것

1. canonical pixel tensor order는 `[B, C, T, H, W]`
2. v1 default latent shape는 `[B, 16, 21, 64, 64]`
3. token sequence shape는 `[B, 21504, 1536]`
4. `condition_mask = 1` 은 **known** 이다
5. loss는 `unknown_mask` 로 계산한다
6. `relative_position`은 raw frame 좌표가 아니라 **target-local resized 좌표**다
7. token_timestep_map은 batch-aware `[B, N]` 지원이 필요하다
8. 16px grid가 깨지면 token-wise mask/timestep logic도 깨진다

