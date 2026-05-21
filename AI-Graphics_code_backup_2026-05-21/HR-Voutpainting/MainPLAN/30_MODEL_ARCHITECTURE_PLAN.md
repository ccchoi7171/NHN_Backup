# Model Architecture Plan

## 1. 목적

이 문서는 Wan2.1-T2V-1.3B 기반 outpainting 모델을 **실제로 어떻게 wiring 할지**를 고정한다.

핵심은 아래 네 축이다.

1. **custom outpaint pipeline**
2. **masked known-region latent conditioning**
3. **batch-aware token-wise timestep map**
4. **self-attn parallel `LayoutAttn` branch**

---

## 2. 무엇을 유지하고 무엇을 바꾸는가

## 그대로 유지
- `WanModel`
- `DiTBlock` 기본 skeleton
- `SelfAttention` / `CrossAttention` / `FFN` 기본 역할
- FlowMatch scheduler
- text prompt flow
- VAE / tokenizer loading 체계

## 새로 만드는 것
- `WanVideoOutpaintPipeline`
- `WanOutpaintTrainingModule`
- `OutpaintSampleBuilder`
- `ConditionLatentBuilder`
- `LayoutEncoderV1`
- `RREEncoder`
- `ParallelLayoutAttention`
- `FlowMatchOutpaintLoss`
- step-level tile prediction merge inference wrapper

## 최소 patch만 넣을 곳
- `diffsynth/diffsynth/models/wan_video_dit.py`
  - `DiTBlock` 에 `layout_attn` hook 추가
- 필요 시 `configs/model_configs.py`
  - custom variant 등록

---

## 3. 권장 파일 구조

## 새 파일
| 파일 | 역할 |
| --- | --- |
| `diffsynth/diffsynth/models/wan_video_layout_attn.py` | `ParallelLayoutAttention` |
| `diffsynth/diffsynth/models/wan_video_layout_encoder.py` | `LayoutEncoderV1`, `RREEncoder` |
| `diffsynth/diffsynth/pipelines/wan_video_outpaint.py` | outpaint 전용 pipeline, units, model_fn, loss helper |
| `diffsynth/examples/wanvideo_outpaint/model_training/train.py` | outpaint 전용 training entry |
| `diffsynth/examples/wanvideo_outpaint/model_training/full/Wan2.1-T2V-1.3B-LayoutAttn.sh` | 실험 실행 스크립트 |

## 수정 파일
| 파일 | 수정 목적 |
| --- | --- |
| `diffsynth/diffsynth/models/wan_video_dit.py` | `DiTBlock` hook 추가 |
| 필요 시 `diffsynth/diffsynth/configs/model_configs.py` | custom model config name 등록 |

---

## 4. v1 전체 구조 요약

v1 시스템은 아래 6개 logical module로 나눈다.

1. `OutpaintSampleBuilder`
2. `ConditionLatentBuilder`
3. `LayoutEncoderV1`
4. `RREEncoder`
5. `ParallelLayoutAttention`
6. `FlowMatchOutpaintLoss`

이 중:
- 1~4는 backbone 바깥에서 입력을 준비
- 5는 backbone 내부 branch
- 6은 학습 시점 조립/손실 계산

---

## 5. `WanVideoOutpaintPipeline` 권장 unit 순서

stock `WanVideoPipeline.units`를 그대로 쓰지 않고,
outpaint 전용 pipeline에서 아래 순서를 권장한다.

1. `WanVideoUnit_ShapeChecker`
2. `WanVideoUnit_NoiseInitializer`
3. `WanVideoUnit_PromptEmbedder`
4. `OutpaintSampleBuilderUnit`
5. `OutpaintLatentEncodeUnit`
6. `LayoutEncodeUnit`
7. optional debug / cfg helper units

### 중요한 차이
stock `InputVideoEmbedder`는 `input_video -> input_latents` 만 만들지만,
outpaint는 아래 여러 입력이 동시에 필요하다.

- `target_video`
- `anchor_video`
- `condition_video`
- `condition_mask_video`
- `input_latents` (= target_latents)
- `condition_latents`
- `condition_mask_latents`
- `relative_position`
- `layout_dit_input`

즉 outpaint는 **전용 unit 묶음**이 필요하다.

---

## 6. `OutpaintSampleBuilder`의 책임

입력:
- `input_video` (loader가 준 raw 81-frame clip, list[PIL])
- `height=512`, `width=512`, `num_frames=81`
- sample config

출력:
- `target_video`
- `anchor_video`
- `condition_video`
- `condition_mask_video`
- `loss_mask_video`
- `relative_position`
- `sample_meta`

### 여기서 아직 하지 않는 것
- VAE encode
- layout token 생성
- timestep-map 생성
- noisy latent 조립

이것들은 다음 단계에서 한다.

---

## 7. `ConditionLatentBuilder`의 책임

입력:
- `target_video`
- `condition_video`
- `condition_mask_video`

출력:
- `input_latents` (= target_latents)
- `condition_latents`
- `condition_mask_latents`
- `unknown_mask_latents`
- `condition_mask_tokens`

### 권장 처리

```python
input_latents = vae.encode(target_video)
condition_latents = vae.encode(condition_video)
condition_mask_latents = downsample_and_repeat(condition_mask_video)
condition_latents = condition_latents * condition_mask_latents
unknown_mask_latents = 1 - condition_mask_latents
condition_mask_tokens = latent_mask_to_token_mask(condition_mask_latents)
```

### 구현 주의
`condition_mask_tokens` 에 partial token이 생기면 window alignment가 잘못된 것이다.

---

## 8. `LayoutEncoderV1`

## 8.1 입력
- `anchor_video` : `[B, 3, 81, 512, 512]`

## 8.2 출력
- `layout_tokens` : `[B, 64, 1536]` (v1 default)

## 8.3 권장 구조

```text
anchor_video
→ frozen Wan VAE encode
→ anchor_latents [B, 16, 21, 64, 64]
→ lightweight latent projector (3D conv or 1x1x1 + norm)
→ temporal mixing block
→ token compression / resampler
→ Linear(... -> 1536)
→ layout_tokens
```

### v1 default 고정점
- encoder input size = `512×512`
- output token count = `64`
- base Wan VAE는 frozen

### 왜 fixed 64 tokens 인가
- FYC의 fixed token bank 철학을 유지한다.
- 21504 query token에 비해 memory cost가 manageable 하다.
- 초기 ablation이 쉽다.

---

## 9. `RREEncoder`

입력:

```text
relative_position = [dy, dx, anchor_h, anchor_w, target_h, target_w]
```

출력:
- `relative_position_emb: [B, 1, 1536]`

권장 구조:
- 작은 MLP 또는 timestep-style sinusoidal projection

v1 fusion:

```python
layout_tokens_fused = layout_tokens + relative_position_emb
```

즉 v1에서는 가장 단순한 additive fusion부터 시작한다.

---

## 10. `layout_dit_input` 최종 스키마

`layout_dit_input`는 아래 dict로 통일한다.

| key | shape | 설명 |
| --- | --- | --- |
| `layout_tokens` | `[B, 64, 1536]` | anchor-derived token bank |
| `relative_position` | `[B, 6]` | raw geometry |
| `relative_position_emb` | `[B, 1, 1536]` | geometry embedding |
| `condition_mask_tokens` | `[B, 21504]` | token-wise known/unknown map |
| `meta` | dict | debug용 정보 |

v1에서 block이 직접 써야 하는 필수 필드는:
- `layout_tokens`
- `relative_position_emb`

`condition_mask_tokens`는 주로 timestep-map 생성에 쓴다.

---

## 11. `ParallelLayoutAttention`

## 11.1 모듈 철학

LayoutAttn은 text branch가 아니라 **self-attn parallel branch** 다.

즉:
- `Q = current video tokens`
- `K, V = layout_tokens_fused`

형태의 별도 attention branch를 둔다.

## 11.2 권장 기본 설정
- `dim = 1536`
- `num_heads = 12`
- `head_dim = 128`
- self-attn과 같은 head 수 사용
- v1에서는 layout K/V 쪽에 별도 RoPE를 넣지 않는다

### 이유
layout token bank는 spatial memory 역할이지, video latent token과 동일한 3D grid token이 아니다.
따라서 v1에서는 Q 쪽만 video token stream 문맥을 따르고, layout memory는 plain learned memory로 다룬다.

## 11.3 출력 결합

```python
residual = base_sa + layout_alpha * layout_sa
```

### `layout_alpha` 규칙
- block별 scalar learnable parameter
- **초기값 0.0** 권장

이렇게 해야:
- 초기 step에서 baseline과 동일하게 시작하고
- `alpha=0` sanity check 가 가능하다.

---

## 12. `DiTBlock` patch 방식

가장 중요한 seam은 `diffsynth/diffsynth/models/wan_video_dit.py::DiTBlock.forward()` 이다.

### 권장 signature

```python
def forward(self, x, context, t_mod, freqs, layout_dit_input=None):
    ...
```

### 권장 구현 개념

```python
input_x = modulate(self.norm1(x), shift_msa, scale_msa)
base_sa = self.self_attn(input_x, freqs)
if layout_dit_input is not None and hasattr(self, "layout_attn"):
    layout_sa = self.layout_attn(input_x, layout_dit_input)
    residual = base_sa + self.layout_alpha * layout_sa
else:
    residual = base_sa
x = self.gate(x, gate_msa, residual)
```

### UCPE에서 참고할 점
- parallel branch 삽입 패턴
- extra dict 를 block까지 운반하는 방식

### UCPE에서 그대로 가져오지 않을 점
- camera-specific 구조
- camera embedding semantics

---

## 13. custom `model_fn_wan_video_outpaint`가 필요한 이유

stock `model_fn_wan_video()`는 v1 outpaint 요구를 모두 만족하지 않는다.

### 이유 1 — batch-aware token timestep map
stock path는 separated timestep에서 기본적으로 1D vector를 가정한다.
outpaint는 `token_timestep_map: [B, N_tokens]` 를 지원해야 한다.

### 이유 2 — extra inputs
outpaint는 아래를 함께 운반해야 한다.
- `layout_dit_input`
- `condition_mask_tokens`
- optionally debug meta

### 이유 3 — direct masked composition control
known-region composition과 timestep-map 조립을 outpaint branch에서 더 명확히 관리해야 한다.

### 따라서 v1 결정
`wan_video_outpaint.py` 안에
**custom `model_fn_wan_video_outpaint()`** 를 둔다.

---

## 14. custom `FlowMatchOutpaintLoss`

stock `FlowMatchSFTLoss`는:
- full latent noise 추가
- full target 기준 MSE
- known/unknown region 분리 개념 없음

outpaint v1은 아래가 필요하다.

```python
noise = randn_like(target_latents)
noisy_target = scheduler.add_noise(target_latents, noise, t)
model_latents = condition_mask_latents * condition_latents + unknown_mask_latents * noisy_target
token_timestep_map = build_from(condition_mask_tokens, t)
noise_pred = model_fn_outpaint(...)
training_target = scheduler.training_target(target_latents, noise, t)
loss = mse_on_unknown_only(noise_pred, training_target, unknown_mask_latents)
```

즉 loss는 scheduler 자체를 바꾸는 것이 아니라,
**input latent composition과 masked MSE 부분만 바꾸는 분기**다.

---

## 15. `WanModel.forward()` 를 직접 patch할지 여부

### v1 필수
- `DiTBlock.forward(..., layout_dit_input=None)`
- `model_fn_wan_video_outpaint()`

### v1 optional
- `WanModel.forward(..., layout_dit_input=None)` parity patch

### 이유
실제 train/infer는 pipeline의 `model_fn` 경로를 타므로,
v1 필수 경로는 `model_fn` + `DiTBlock` 이다.

즉 구현 우선순위는:
1. `DiTBlock` hook
2. custom `model_fn`
3. direct `WanModel.forward` parity

순서가 맞다.

---

## 16. v1에서 일부러 제외하는 복잡도

1. USP / sequence-parallel 대응 custom branch 최적화
2. CFG merge 특수 경로 최적화
3. SAM/CLIP hybrid LE
4. all-block insertion
5. dynamic per-frame geometry

v1 목표는 **single-path correctness** 다.

---

## 17. 이 문서의 핵심 결론

1. outpaint는 stock `wan_video.py` 위에 if문 몇 개 추가하는 수준이 아니다.
2. `WanVideoOutpaintPipeline` + `model_fn_wan_video_outpaint` + `FlowMatchOutpaintLoss` 삼각형이 필요하다.
3. `LayoutAttn`은 separate module, `DiTBlock` self-attn residual에 병렬 삽입한다.
4. `LayoutEncoderV1`은 frozen Wan VAE 기반 64-token bank로 시작한다.
5. batch-aware token timestep map 지원이 custom model_fn의 핵심 이유다.

