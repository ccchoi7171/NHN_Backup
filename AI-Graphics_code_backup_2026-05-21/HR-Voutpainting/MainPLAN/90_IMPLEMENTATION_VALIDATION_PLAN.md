# Implementation and Validation Plan

## 1. 목적

이 문서는 실제 구현 순서와 검증 기준을 고정한다.

중요한 원칙:
- 한 번에 다 바꾸지 않는다.
- **baseline 확인 → data path 고정 → masked conditioning → LayoutAttn → tiled inference** 순으로 간다.
- 각 단계는 “성공 판정 기준”이 있어야 한다.

---

## 2. 구현 전에 반드시 확인할 문서

| 작업 | 먼저 읽을 문서 |
| --- | --- |
| CSV / loader / sample build | `20_DATA_TASK_PLAN.md` |
| tensor shape / timestep-map | `25_TENSOR_CONTRACTS.md` |
| model_fn / loss / block patch | `30_MODEL_ARCHITECTURE_PLAN.md` |
| train / infer loop | `40_TRAINING_INFERENCE_PLAN.md` |

즉 구현자가 처음 여는 문서는 코드가 아니라 **MainPLAN 문서**여야 한다.

---

## 3. 권장 구현 순서

## Milestone 0 — baseline Wan2.1-T2V-1.3B smoke test

### 목표
stock `Wan2.1-T2V-1.3B` 학습/추론 예제가 로컬에서 정상 동작하는지 확인

### 해야 할 일
- existing `diffsynth` example 실행
- model loading / training step / inference step smoke test

### 성공 기준
- 1 step training 가능
- 1 clip inference 가능
- weights / tokenizer / VAE 경로 문제 없음
- baseline asset 해석이 `Wan2.1-T2V-1.3B diffusion + UMT5-XXL + Wan2.1_VAE` 조합과 일치

### 이 단계에서 아직 하지 않을 것
- outpaint sample builder
- custom loss
- LayoutAttn

---

## Milestone 1 — raw data path + OutpaintSampleBuilder

### 목표
OpenVid CSV에서 `target_video / anchor_video / condition_video / condition_mask / relative_position`를 안정적으로 생성

### 권장 파일
- `diffsynth/examples/wanvideo_outpaint/model_training/train.py`
- `diffsynth/diffsynth/pipelines/wan_video_outpaint.py`

### 확인해야 할 핵심 계약
- CSV alias normalize (`video_path/video`, `caption/prompt`)
- 81-frame random clip load
- no center crop at loader
- 16px grid aligned windows
- `condition_mask = 1 means known`

### 성공 기준
- sample 한 개를 시각화했을 때 geometry가 맞음
- anchor와 target 관계가 `sample_meta` 로 설명 가능함
- `condition_video == target_video * condition_mask_video` 가 눈으로 맞음
- 100개 랜덤 sample inspection에서 파손 비율이 매우 낮음

### 저장해야 할 artifact
- target / anchor / condition / mask PNG or GIF dump
- relative_position JSON/text dump
- sampled raw window coordinates dump

---

## Milestone 2 — latent path + masked loss만 연결

### 목표
LayoutAttn 없이도 outpainting task가 학습되도록 masked latent conditioning 경로를 구축

### 해야 할 일
- `target_video -> input_latents`
- `condition_video -> condition_latents`
- `condition_mask_video -> condition_mask_latents`
- `condition_mask_tokens`
- `FlowMatchOutpaintLoss`
- batch-aware `token_timestep_map`

### 성공 기준
- forward/backward 정상
- `target_latents`, `condition_latents`, `condition_mask_latents` shape가 문서 계약과 일치
- known region drift가 거의 없음
- very small subset overfit 가능

### 이 단계에서 아직 하지 않을 것
- LayoutAttn
- SAM LE
- full tiled inference

---

## Milestone 3 — LayoutEncoderV1 + LayoutAttn 추가

### 목표
custom branch를 실제로 붙이고 학습되게 만들기

### 권장 파일
- `diffsynth/diffsynth/models/wan_video_layout_encoder.py`
- `diffsynth/diffsynth/models/wan_video_layout_attn.py`
- `diffsynth/diffsynth/models/wan_video_dit.py` patch

### 확인 포인트
- `layout_tokens` shape `[B, 64, 1536]`
- `relative_position_emb` shape `[B, 1, 1536]`
- `layout_alpha` init = 0.0
- `layout_attn` output shape = base self-attn residual shape

### 성공 기준
- 삽입 block에서 branch output shape 정상
- `alpha=0` 일 때 baseline과 동일한 출력
- `alpha>0` 일 때 학습 loss 감소 확인
- small subset에서 baseline보다 boundary/structure 개선 경향 확인

---

## Milestone 4 — 전용 training entry 정리

### 목표
실험을 반복 가능한 train script로 고정

### 권장 파일
- `diffsynth/examples/wanvideo_outpaint/model_training/train.py`
- `diffsynth/examples/wanvideo_outpaint/model_training/full/Wan2.1-T2V-1.3B-LayoutAttn.sh`

### 성공 기준
- OpenVid CSV path만 바꿔 여러 split 실행 가능
- checkpoint 저장/재개 가능
- config 인자만으로 major ablation 제어 가능
- baseline / masked-only / LayoutAttn-on 실험을 같은 스크립트 family에서 돌릴 수 있음

---

## Milestone 5 — round/tile inference 추가

### 목표
실제 outpainting inference 루프 구현

### 해야 할 일
- round canvas size scheduler
- anchor reuse per round
- tile generator (512×512 fixed tile)
- **per-denoise-step tile prediction merge**
- overlap-aware Gaussian blender
- known-region reclamp
- round output carry-over

### 성공 기준
- 단일 tile inference 정상
- multi-tile `per-step merge` 정상
- contributor normalization 정상
- round 0 -> round 1 carry-over 정상
- final decoded round output이 source와 known region에서 잘 맞음

---

## 4. 추천 파일별 책임 분리

| 파일 | 책임 |
| --- | --- |
| `wan_video_outpaint.py` | outpaint task-specific pipeline / sample builder / custom model_fn / loss helper |
| `wan_video_layout_encoder.py` | anchor -> layout token bank, RRE embedding |
| `wan_video_layout_attn.py` | DiT block용 custom attention branch |
| `wan_video_dit.py` | block hook point만 최소 수정 |
| `examples/.../train.py` | CLI / dataset wiring / launch |

원칙:
- generic code는 최소 수정
- outpainting 로직은 dedicated file로 분리
- DiT backbone patch는 짧고 명확하게 유지

---

## 5. 검증 우선순위

## 5.1 구조 검증
- tensor shape
- mask semantics
- geometry consistency
- 16px grid alignment
- train/infer contract 일치

## 5.2 학습 검증
- tiny subset overfit
- loss 감소
- known region preservation
- unknown region generation 여부
- `alpha=0` baseline parity

## 5.3 추론 검증
- tile coverage correctness
- Gaussian overlap normalization
- global scheduler step ordering
- round carry-over correctness

## 5.4 품질 검증
- seam quality
- temporal consistency
- prompt alignment
- expansion realism

---

## 6. 필수 시각화 / 디버그 산출물

각 실험에서 최소한 아래는 저장해야 한다.

1. `anchor_video`
2. `target_video`
3. `condition_video`
4. `condition_mask_video`
5. `relative_position` dump
6. `sample_meta` dump
7. output video
8. optional `condition_mask_tokens` occupancy summary

이게 없으면 geometry bug와 timestep-map bug를 잡기 어렵다.

---

## 7. 문서 계약 체크리스트

구현 후 아래를 반드시 문서와 대조한다.

| 체크 항목 | 기대값 |
| --- | --- |
| canonical pixel tensor order | `[B, C, T, H, W]` |
| default latent shape | `[B, 16, 21, 64, 64]` |
| token count | `21504` |
| `condition_mask` semantics | `known=1` |
| loss mask semantics | `unknown=1` |
| `relative_position` 좌표계 | target-local resized coords |
| anchor reuse policy | one anchor per round |
| tile merge location | before global scheduler step |

이 표 중 하나라도 다르면 MainPLAN 위반이다.

---

## 8. 어블레이션 표준 세트

| 실험명 | 차이점 | 목적 |
| --- | --- | --- |
| A0 | masked latent only | layout 없이도 task가 되는지 |
| A1 | A0 + LayoutAttn | layout branch 순효과 |
| A2 | A1 - RRE | geometry embedding 필요성 |
| A3 | A1 with different block count | insertion 범위 영향 |
| A4 | A1 with alternative LE | encoder choice 영향 |

핵심은 항상 **A0 대비 A1** 이다.

---

## 9. 실패 시 해석 가이드

| 현상 | 가장 먼저 의심할 것 |
| --- | --- |
| token-wise timestep이 이상함 | `[B,N]` timestep map reshape bug |
| known region만 유독 흔들림 | reclamp 위치 / mask semantics / token_timestep_map 조립 순서 확인 |
| 구조는 맞는데 내용이 안 따라옴 | layout token bank 품질 부족 / LE 약함 |
| 내용은 따라오는데 배치가 틀림 | `relative_position` 계산 bug |
| 학습이 너무 느림 | all-block insertion / layout token 수 과다 |
| inference seam이 깨짐 | Gaussian overlap weighting / contributor normalization bug |
| 일부 sample에서 mixed token 발생 | 16px grid alignment 위반 |

---

## 10. v1 완료 판정 기준

v1 완료로 인정하려면 최소 아래를 만족해야 한다.

1. OpenVid CSV alias를 받아 실제 학습이 돈다.
2. sample geometry가 시각적으로 맞다.
3. latent/timestep/map shape가 문서 계약과 일치한다.
4. known region이 추론 중 안정적으로 유지된다.
5. unknown region이 실제로 생성된다.
6. `LayoutAttn on` 이 `masked-only baseline` 대비 구조적 개선을 보인다.
7. tile + round inference가 최소 1개 설정에서 동작한다.

---

## 11. v1에서 일부러 미루는 것

1. SAM v1 도입
2. all-block full insertion
3. sequence-parallel 특수 최적화
4. audio / S2V 경로
5. 720p direct training
6. dynamic per-frame moving geometry

MainPLAN의 목적은 “가능한 걸 다 적는 것”이 아니라,
**가장 먼저 완성해야 할 구조를 고정하는 것**이다.



---

## 12. Wan2.1 정합성 + 방법론 효과성 48-step 사전 검증

이 섹션은 **코드 구현 전** 설계/주석/계약만으로 먼저 검증해야 하는 항목들이다.
아래 48개 중 하나라도 실패하면 구현 전에 문서를 다시 고친다.

### A. backbone / stock contract (1-10)
1. 주 백본이 `Wan2.1-T2V-1.3B`로 고정되어 있는가
2. tokenizer baseline이 `Wan-AI/Wan2.1-T2V-1.3B`용 UMT5-XXL로 적혀 있는가
3. DiT가 `has_image_input=False`로 적혀 있는가
4. `patch_size=[1,2,2]`가 명시되어 있는가
5. `in_dim=16`이 명시되어 있는가
6. `out_dim=16`이 명시되어 있는가
7. `dim=1536`이 명시되어 있는가
8. `num_heads=12`가 명시되어 있는가
9. `num_layers=30`이 명시되어 있는가
10. `WanVideoVAE(z_dim=16, upsampling_factor=8)`가 명시되어 있는가

### B. input surface contract (11-20)
11. stock baseline positive text input이 `prompt`로 고정되어 있는가
12. stock baseline video input이 `input_video`로 적혀 있는가
13. stock baseline geometry input이 `height`, `width`, `num_frames`로 적혀 있는가
14. raw sample 단계에 `target_video`가 포함되는가
15. raw sample 단계에 `anchor_video`가 포함되는가
16. raw sample 단계에 `condition_video`가 포함되는가
17. raw sample 단계에 `condition_mask_video`가 포함되는가
18. raw sample 단계에 `relative_position`이 포함되는가
19. debug/trace를 위한 `sample_meta`가 포함되는가
20. latent/layout 단계 추가 입력으로 `layout_tokens`, `relative_position_emb`, `condition_mask_tokens`, `token_timestep_map`이 포함되는가

### C. data / geometry contract (21-30)
21. 외부 CSV alias가 `video_path/video` 와 `caption/prompt` 둘 다 허용되는가
22. 내부 canonical key가 `video`, `prompt`로 통일되는가
23. loader 단계에서 center crop을 하지 않는가
24. random temporal clip만 먼저 뽑는가
25. 한 sample 안에서 same geometry over all 81 frames가 유지되는가
26. spatial target/window/tile이 512×512로 고정되는가
27. anchor resize는 LE 입력용 normalize size일 뿐이라고 적혀 있는가
28. 실제 anchor 원래 크기 정보는 `relative_position`이 보존한다고 적혀 있는가
29. `relative_position` 좌표계가 target-local resized coords로 고정되는가
30. 모든 window / overlap / padding / tile boundary가 16px grid에 정렬되는가

### D. tensor / loss contract (31-40)
31. canonical tensor order가 `[B, C, T, H, W]`로 고정되는가
32. default latent shape가 `[B, 16, 21, 64, 64]`로 적혀 있는가
33. token count가 `21504`로 적혀 있는가
34. layout token shape가 `[B, 64, 1536]`로 적혀 있는가
35. relative position embedding shape가 `[B, 1, 1536]`로 적혀 있는가
36. `condition_mask_tokens` shape가 `[B, 21504]`로 적혀 있는가
37. `condition_mask` semantics가 `known=1`로 고정되는가
38. `unknown_mask = 1 - condition_mask` 규칙이 적혀 있는가
39. `model_latents = condition_mask_latents * condition_latents + unknown_mask_latents * noisy_target` 식이 적혀 있는가
40. loss가 unknown region에서만 계산된다고 적혀 있는가

### E. model / inference / effectiveness contract (41-48)
41. `LayoutAttn`이 text cross-attn이 아니라 self-attn residual 병렬 branch로 적혀 있는가
42. `layout_alpha=0` baseline parity 검증 규칙이 적혀 있는가
43. round당 anchor 1개 / layout encode 1회 규칙이 적혀 있는가
44. tile prediction merge가 global scheduler step 이전에 일어난다고 적혀 있는가
45. known-region reclamp가 매 global scheduler step 이후 수행된다고 적혀 있는가
46. final output canvas aspect와 tile/window size가 분리되어 설명되는가
47. Wan2.1에서도 방법론이 유효한 이유(known/unknown latent composition, 16px token alignment, parallel LayoutAttn)가 적혀 있는가
48. scaffold 파일들은 여전히 구현 없는 주석/placeholder 상태를 유지하는가
