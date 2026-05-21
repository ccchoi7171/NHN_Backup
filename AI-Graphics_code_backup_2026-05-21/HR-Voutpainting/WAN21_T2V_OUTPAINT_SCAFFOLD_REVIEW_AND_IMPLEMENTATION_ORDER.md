# WAN2.1-T2V Outpaint Scaffold Review and Implementation Order

이 문서는 `MainPLAN`과 현재 추가된 스캐폴드 주석을 함께 읽은 뒤,
**Wan2.1-T2V-1.3B 기반 video outpainting 구현을 어떤 순서로 시작해야 하는지**를
헷갈리지 않게 정리한 구현 전용 안내서다.

대상 스캐폴드:
- `diffsynth/examples/wanvideo_outpaint/model_training/train.py`
- `diffsynth/examples/wanvideo_outpaint/inference/infer.py`
- `diffsynth/examples/wanvideo_outpaint/tools/inspect_outpaint_sample.py`
- `diffsynth/examples/wanvideo_outpaint/tools/validate_outpaint_scaffold.py`
- `diffsynth/diffsynth/pipelines/wan_video_outpaint.py`
- `diffsynth/diffsynth/models/wan_video_outpaint_layout.py`

---

## 0. 한 줄 결론

현재 스캐폴드는 **논리적으로는 맞는 방향**이다.

즉,
- `Wan2.1-T2V-1.3B` stock skeleton 위에
- `masked latent conditioning`
- `batch-aware token_timestep_map`
- `DiT self-attn parallel branch LayoutAttn`
- `FYC식 round/tile inference`

를 얹는 구조는 **실제로 구현 가능한 설계**다.

다만 이게 성립하려면, 아래 4가지를 반드시 지켜야 한다.

1. **stock loader를 그대로 쓰면 안 된다**
   - stock loader는 `center crop + frame 0부터 고정 시작`이다.
   - 현재 계획은 `no center crop + random 81-frame clip` 이므로 별도 loader 경로가 필요하다.

2. **stock `WanVideoUnit_InputVideoEmbedder`를 그대로 믿으면 안 된다**
   - outpaint 학습은 `raw clip -> target/anchor/condition` 으로 분기한 뒤,
     `target_latents`와 `condition_latents`를 각각 가져야 한다.
   - 즉 단일 `input_video -> input_latents` stock 경로만으로는 부족하다.

3. **custom `model_fn_wan_video_outpaint()`가 사실상 필수다**
   - stock `model_fn_wan_video()`는 scalar timestep 중심이다.
   - outpaint는 `token_timestep_map [B, 21504]` 와 `layout_dit_input` 운반이 필요하다.

4. **LayoutAttn은 `wan_video_outpaint_layout.py`만으로 완성되지 않는다**
   - 진짜 seam은 `diffsynth/diffsynth/models/wan_video_dit.py::DiTBlock.forward()` 에 있다.
   - 즉 `layout module` + `block hook` + `model_fn transport` 세 군데가 함께 맞물려야 한다.

---

## 1. 이번 검토에서 확인한 논리 흐름

## 1.1 학습 경로: 논리적으로 성립함

의도된 학습 흐름은 아래처럼 닫힌다.

```text
CSV row
-> alias normalization
-> raw clip load (81f, no center crop, random temporal start)
-> OutpaintSampleBuilder
-> target_video / anchor_video / condition_video / condition_mask_video / relative_position / sample_meta
-> ConditionLatentBuilder
-> target_latents / condition_latents / condition_mask_latents / condition_mask_tokens / token_timestep_map
-> model_fn_wan_video_outpaint
-> FlowMatchOutpaintLoss (unknown-only)
```

이 경로는 `MainPLAN`과 스캐폴드 주석 기준으로 일관적이다.

특히 중요한 점:
- `condition_mask = 1` 이 known 의미로 고정되어 있고,
- loss는 `unknown_mask = 1 - condition_mask` 위에서 계산하도록 설계되어 있으며,
- `Wan2.1-T2V-1.3B` 의 latent/token 계약과도 맞다.

### 학습 경로에서 반드시 주의할 실제 구현 포인트

#### A. loader 단계
stock `UnifiedDataset.default_video_operator()` 는 결국
`LoadVideo(..., frame_processor=ImageCropAndResize(...))` 를 사용한다.
즉 기본 경로는:
- 프레임 0부터 순서대로 읽고
- spatially center crop 한다.

이건 현재 계획과 충돌한다.

현재 계획이 맞으려면 loader는 최소한 아래 둘을 새로 만족해야 한다.
- **random temporal start**
- **no center crop**

#### B. 81-frame 고정 계약
stock `LoadVideo` 는 영상 길이가 짧으면 requested frame 수보다 적은 길이를 반환할 수 있다.
그러면 아래 계약이 깨진다.
- `target_latents [B,16,21,64,64]`
- `condition_mask_tokens [B,21504]`

따라서 v1에서는 반드시 둘 중 하나를 고정해야 한다.
- **81f 미만 샘플 drop/filter**
- 또는 **명시적 temporal pad/repeat 정책**

이 결정 없이 구현을 시작하면 중간 shape가 흔들린다.

#### C. stock `input_video` 의미 재정의 필요
stock train path에서는 `data["video"] -> input_video -> input_latents` 가 baseline이다.
하지만 outpaint는 학습 대상이 `raw clip 전체`가 아니라 `target_video` 다.

따라서 outpaint path에서는 반드시 둘 중 하나가 필요하다.
- `input_video`를 outpaint 의미에 맞게 **target_video로 재지정**
- 또는 stock input-video embedder를 쓰지 않고 **ConditionLatentBuilder에서 직접 VAE encode**

v1에서는 두 번째가 더 안전하다.

---

## 1.2 추론 경로: 논리적으로 성립함

의도된 추론 흐름은 아래처럼 닫힌다.

```text
source video
-> fit-inside resize + pad
-> round-0 known canvas
-> round anchor 선택
-> layout token 1회 생성
-> overlapping tile window 생성
-> tile-local condition_video / condition_mask / relative_position 생성
-> 각 denoise step에서 tile별 model prediction
-> per-step tile prediction merge
-> global scheduler step 1회
-> known-region reclamp
-> 다음 step / 다음 round
```

이 흐름은 `Follow-Your-Canvas`의 핵심 아이디어를 Wan 구조로 옮긴 것으로서 타당하다.

### 중요한 점
FYC 원본 `multi_diffuse()` 는 사실상 **tile별 `scheduler.step` 후 latent를 합치는 구조**다.
하지만 현재 `MainPLAN`과 스캐폴드는 이를 그대로 복제하지 않고,
**tile prediction을 먼저 merge한 뒤 global scheduler step을 1회 수행**하는 쪽으로 고정했다.

이 선택은 Wan outpaint에는 더 안전하다.
이유:
- 한 timestep에서 canvas 전체가 하나의 latent 상태를 공유하게 되어
- known-region reclamp와 overlap normalization을 일관되게 적용할 수 있기 때문이다.

즉 inference 설계는 **논리적으로 타당하고**, 오히려 Wan용으로 더 정리된 형태다.

---

## 1.3 LayoutAttn: 방향은 맞지만, 세 군데가 함께 구현되어야만 완성됨

현재 `wan_video_outpaint_layout.py` 의 설계 방향은 맞다.

핵심은:
- `Q = current video tokens`
- `K,V = layout token memory`
- output shape는 base self-attn residual과 동일
- `layout_alpha=0` 에서 baseline parity 가능

이 철학은 맞다.

하지만 LayoutAttn은 아래 세 군데가 동시에 연결되어야 실제로 동작한다.

1. `diffsynth/diffsynth/models/wan_video_outpaint_layout.py`
   - `LayoutEncoderV1`
   - `RREEncoder`
   - `ParallelLayoutAttention`

2. `diffsynth/diffsynth/models/wan_video_dit.py`
   - `DiTBlock.forward(..., layout_dit_input=None)` seam
   - `base_sa + layout_alpha * layout_sa`

3. `diffsynth/diffsynth/pipelines/wan_video_outpaint.py`
   - `layout_dit_input` 를 model_fn에서 block까지 실제로 운반

즉 지금 스캐폴드는 **LayoutAttn 개념을 잘 잡고는 있지만**,
아직은 `layout module 파일`만 잡혀 있을 뿐이고,
진짜 동작 seam은 아직 구현 대상이다.

---

## 2. 현재 스캐폴드에서 부족하지만 반드시 고정해야 할 것

아래는 구현 전에 이미 결정을 내려야 하는 항목들이다.

### 2.1 temporal clip 정책
반드시 고정:
- training은 **81f exact** 인가?
- 81f 미만 영상은 drop 인가, pad 인가?
- inference도 v1은 **81f only** 인가, 아니면 temporal chunking 허용인가?

권장:
- **v1 training = 81f exact only**
- **v1 inference = 81f only 또는 81f chunk only**

### 2.2 sample builder의 입력 타입 owner
반드시 고정:
- `OutpaintSampleBuilder`가 `list[PIL]` 를 입력으로 받는가?
- 아니면 먼저 tensor `[B,C,T,H,W]` 로 바꾼 뒤 geometry를 만드는가?

권장:
- loader는 `list[PIL]` 까지만 담당
- `OutpaintSampleBuilder` 초입에서 canonical tensor `[B,C,T,H,W]` 로 변환

이렇게 해야 geometry / mask / debug dump가 더 일관된다.

### 2.3 training에서 layout을 언제 켤지
현재 주석은 이 점을 잘 잡고 있다.

권장 고정:
- **M1~M2: masked-only baseline**
- **M3 이후: LayoutAttn on**

이 순서를 깨면 failure source가 섞인다.

### 2.4 inference에서 tile skip 규칙
반드시 고정:
- known overlap이 0인 tile을 정말 skip할지
- skip 시 그 tile의 unknown-only 영역은 다음 round에서 채울지
- 또는 최소 known anchor가 있는 tile만 현재 round 대상일지

권장:
- **v1은 known overlap이 있는 tile만 현재 round에서 생성**
- 나머지는 round scheduler가 다음 round에서 다루도록 설계

### 2.5 `condition_mask_tokens`의 역할
현재 계획상 `condition_mask_tokens` 는 주로:
- `token_timestep_map` 생성
- occupancy sanity check

에 쓴다.

권장:
- v1 LayoutAttn 자체는 `condition_mask_tokens`를 직접 쓰지 말고,
- masked composition / timestep map 쪽에서만 먼저 사용

즉 LayoutAttn은 처음엔 단순하게 유지하는 것이 맞다.

---

## 3. 구현 순서 — 반드시 이 순서로 진행

이 섹션이 가장 중요하다.

아래 순서는 **디버깅 cost를 최소화하고**,
**failure source를 한 번에 하나씩만 추가**하도록 짜여 있다.

---

## Step 1 — `wan_video_outpaint.py` 에서 sample geometry부터 구현

열 파일:
- `diffsynth/diffsynth/pipelines/wan_video_outpaint.py`

먼저 구현할 것:
- `OutpaintSampleBuilder`

여기서 해야 할 일:
- raw clip 입력 받기
- canonical tensor화
- 81f / 512x512 / 16px grid 계약 검증
- `target_video`
- `anchor_video`
- `condition_video`
- `condition_mask_video`
- `loss_mask_video`
- `relative_position`
- `sample_meta`
생성

이 단계에서 **절대 구현하지 말 것**:
- LayoutAttn
- custom model_fn
- tiled inference

이 단계의 종료 조건:
- 사람이 dump를 봤을 때 geometry가 맞는지 설명 가능해야 함

---

## Step 2 — sample inspection tool 구현

열 파일:
- `diffsynth/examples/wanvideo_outpaint/tools/inspect_outpaint_sample.py`

구현할 것:
- `OutpaintSampleBuilder` 결과를 시각적으로 검증하는 도구

최소 확인 항목:
- target / anchor / condition frame dump
- mask overlay dump
- `condition_video == target_video * condition_mask_video`
- `relative_position` dump
- known/unknown 비율 요약
- 16px alignment 위반 경고

이 단계를 먼저 하는 이유:
- geometry bug는 model bug보다 훨씬 싸게 잡힌다.

---

## Step 3 — same 파일에서 latent conditioning 구현

열 파일:
- `diffsynth/diffsynth/pipelines/wan_video_outpaint.py`

다음으로 구현할 것:
- `ConditionLatentBuilder`

여기서 해야 할 일:
- target / condition video를 Wan VAE latent로 encode
- `target_latents`
- `condition_latents`
- `condition_mask_latents`
- `unknown_mask_latents`
- `condition_mask_tokens`
생성
- partial token 발생 여부 검증

이 단계에서 아직 하지 말 것:
- LayoutAttn
- round/tile inference

이 단계의 종료 조건:
- `target_latents [B,16,21,64,64]`
- `condition_mask_tokens [B,21504]`
계약이 안정적으로 나와야 함

---

## Step 4 — training entry에서 custom loader + data wiring 구현

열 파일:
- `diffsynth/examples/wanvideo_outpaint/model_training/train.py`

구현할 것:
- CSV alias normalization
- `video_path/video`, `caption/prompt` canonicalization
- custom dataset/operator assembly
- **no center crop + random 81f clip** loader 연결
- `OutpaintSampleBuilder` / `ConditionLatentBuilder` 를 호출하는 training entry wiring

이 단계의 핵심 포인트:
- stock `UnifiedDataset.default_video_operator()` 를 그대로 쓰지 않는다.
- stock `input_video -> input_latents` 의미를 그대로 두지 않는다.

이 단계의 종료 조건:
- 학습 루프 진입 전, sample/latent dump가 재현 가능해야 함

---

## Step 5 — masked-only custom loss/model_fn 구현

열 파일:
- `diffsynth/diffsynth/pipelines/wan_video_outpaint.py`

구현할 것:
- `model_fn_wan_video_outpaint()`
- `FlowMatchOutpaintLoss`

이 단계에서 해야 할 일:
- scalar timestep이 아니라 **batch-aware `token_timestep_map [B,21504]`** 지원
- `model_latents = condition_mask_latents * condition_latents + unknown_mask_latents * noisy_target`
- unknown-only masked MSE
- 아직 layout branch 없이 baseline masked-only training 가능하게 만들기

이 단계의 종료 조건:
- **LayoutAttn 없이도** train step이 논리적으로 닫혀야 함

---

## Step 6 — training entry에서 masked-only run을 먼저 완성

열 파일:
- `diffsynth/examples/wanvideo_outpaint/model_training/train.py`

구현할 것:
- Step 5의 custom model_fn/loss를 실제 학습 entry에 연결
- debug toggle
- ablation toggle (`masked_only`, `layout_on`)

이 단계의 목표:
- 첫 성공 기준은 **masked-only baseline이 도는 것**이다.

주의:
- LayoutAttn 코드를 먼저 넣고 이 단계로 오면 디버깅이 어려워진다.

---

## Step 7 — layout module 구현

열 파일:
- `diffsynth/diffsynth/models/wan_video_outpaint_layout.py`

구현할 것:
- `LayoutEncoderV1`
- `RREEncoder`
- `ParallelLayoutAttention`

여기서 해야 할 일:
- anchor_video -> layout_tokens `[B,64,1536]`
- relative_position -> relative_position_emb `[B,1,1536]`
- layout memory + geometry fusion
- `layout_alpha=0` parity 전제 유지

이 단계 종료 조건:
- layout branch 단독 unit test 또는 tensor-shape check가 가능해야 함

---

## Step 8 — 실제 DiT seam patch 구현

열 파일:
- `diffsynth/diffsynth/models/wan_video_dit.py`

구현할 것:
- `DiTBlock.forward(..., layout_dit_input=None)`
- self-attn residual 병렬 branch
- 필요 시 block-level attribute patch helper

권장 구현 철학:
- stock self-attn 유지
- `base_sa + layout_alpha * layout_sa`
- text cross-attn 경로는 건드리지 않음
- outpaint path에서만 opt-in

선택적 후순위:
- `WanModel.forward(..., layout_dit_input=None)` parity patch

하지만 v1 필수는 아니다.

---

## Step 9 — layout transport를 model_fn에 연결

열 파일:
- `diffsynth/diffsynth/pipelines/wan_video_outpaint.py`

구현할 것:
- `layout_dit_input` 생성
- `model_fn_wan_video_outpaint()` -> block loop 까지 전달
- gradient checkpoint path에서도 동일하게 전달

이 단계의 핵심:
- LayoutAttn은 모듈만 구현해도 안 되고,
- model_fn이 실제로 `layout_dit_input` 을 block까지 운반해야 한다.

이 단계 종료 조건:
- `layout_alpha=0` 에서 masked-only baseline과 동일 동작
- `layout_alpha>0` 에서 branch가 실제로 켜짐

---

## Step 10 — round/tile inference helper 구현

열 파일:
- `diffsynth/diffsynth/pipelines/wan_video_outpaint.py`

구현할 것:
- `RoundTileInferenceHelper`

여기서 해야 할 일:
- round scheduler
- tile window generator
- tile-local `condition_video` / `condition_mask` / `relative_position`
- per-step prediction merge
- Gaussian weighting
- contributor normalization
- known-region reclamp

가장 중요한 불변식:
- **tile별 scheduler.step을 하고 나서 합치지 않는다**
- **tile prediction을 먼저 merge하고 global scheduler.step을 1회만 한다**

---

## Step 11 — user-facing inference CLI 구현

열 파일:
- `diffsynth/examples/wanvideo_outpaint/inference/infer.py`

구현할 것:
- source video load
- output canvas / round config / tile config parsing
- outpaint pipeline 호출
- debug dump orchestration

이 파일의 역할:
- orchestration only
- 핵심 로직은 pipeline/helper 쪽에 둔다

---

## Step 12 — 구조 validator 구현

열 파일:
- `diffsynth/examples/wanvideo_outpaint/tools/validate_outpaint_scaffold.py`

마지막으로 구현할 것:
- 현재 설계 불변식 검증 도구

최소 검사:
- 필요한 파일 존재
- stock core 무분별 수정 여부
- tensor 계약 문서 일치 여부
- `known=1` semantics 일치 여부
- `21504` token 계약 일치 여부
- LayoutAttn 경로 / masked-only 경로가 분리되어 있는지

이 도구는 마지막에 구현하는 것이 맞다.
왜냐하면 앞 단계들이 안정화된 뒤 규율을 고정하는 역할이기 때문이다.

---

## 4. 구현 순서 요약표

| 순서 | 파일 | 구현 핵심 |
| --- | --- | --- |
| 1 | `diffsynth/diffsynth/pipelines/wan_video_outpaint.py` | `OutpaintSampleBuilder` |
| 2 | `diffsynth/examples/wanvideo_outpaint/tools/inspect_outpaint_sample.py` | geometry/mask sanity tool |
| 3 | `diffsynth/diffsynth/pipelines/wan_video_outpaint.py` | `ConditionLatentBuilder` |
| 4 | `diffsynth/examples/wanvideo_outpaint/model_training/train.py` | custom loader + data wiring |
| 5 | `diffsynth/diffsynth/pipelines/wan_video_outpaint.py` | `model_fn_wan_video_outpaint` + `FlowMatchOutpaintLoss` |
| 6 | `diffsynth/examples/wanvideo_outpaint/model_training/train.py` | masked-only training run 연결 |
| 7 | `diffsynth/diffsynth/models/wan_video_outpaint_layout.py` | `LayoutEncoderV1`, `RREEncoder`, `ParallelLayoutAttention` |
| 8 | `diffsynth/diffsynth/models/wan_video_dit.py` | `DiTBlock` layout seam patch |
| 9 | `diffsynth/diffsynth/pipelines/wan_video_outpaint.py` | `layout_dit_input` transport wiring |
| 10 | `diffsynth/diffsynth/pipelines/wan_video_outpaint.py` | `RoundTileInferenceHelper` |
| 11 | `diffsynth/examples/wanvideo_outpaint/inference/infer.py` | inference CLI |
| 12 | `diffsynth/examples/wanvideo_outpaint/tools/validate_outpaint_scaffold.py` | structure validator |

---

## 5. 최종 판단

현재 주석 스캐폴드는 **Wan2.1-T2V 기반 outpainting을 구현하기에 충분히 좋은 출발점**이다.

특히 아래 판단은 유지해도 된다.
- `Wan2.1-T2V-1.3B` 를 v1 base로 쓰는 판단
- FYC의 task contract를 Wan latent composition으로 옮기는 판단
- `LayoutAttn = self-attn parallel branch` 판단
- inference에서 **per-step merge + global scheduler step + reclamp** 로 가는 판단

다만 구현은 반드시 아래 순서를 지켜야 한다.

> **geometry/sample correctness → latent conditioning → masked-only training → LayoutAttn → round/tile inference**

이 순서를 지키면 디버깅이 분리된다.
이 순서를 깨면 geometry bug, latent bug, layout bug, tile merge bug가 한 번에 섞인다.

  1. wan_video_outpaint.py — OutpaintSampleBuilder
  2. inspect_outpaint_sample.py — geometry sanity tool
  3. wan_video_outpaint.py — ConditionLatentBuilder
  4. model_training/train.py — custom loader + data wiring
  5. wan_video_outpaint.py — custom model_fn + FlowMatchOutpaintLoss
  6. train.py — masked-only training run
  7. wan_video_outpaint_layout.py — LayoutEncoder/RRE/ParallelLayoutAttention
  8. wan_video_dit.py — DiTBlock seam patch
  9. wan_video_outpaint.py — layout transport wiring
  10. wan_video_outpaint.py — round/tile inference helper
  11. inference/infer.py — inference CLI
  12. validate_outpaint_scaffold.py — structure validator
