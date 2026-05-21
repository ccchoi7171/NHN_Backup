# DiT Base Inference Design

## 1. 문서 목적

이 문서는 `diffsynth` repo의 현재 `wanvideo_outpaint` inference 경로를 기준으로,

- 왜 현재의 **tile-local denoise + post-hoc merge** 구조가 DiT에서 충분히 잘 동작하지 않는지,
- 이를 **DiT-native inference** 관점에서 어떻게 재설계해야 하는지,
- 어떤 단계로 적용해야 현재 checkpoint와의 호환성과 실험 안정성을 유지할 수 있는지

를 정리한 **설계 문서**이다.

이 문서는 **코드 수정 전의 설계 산출물**이며, 주장은 현재 코드 경로에 대한 근거를 포함한다.

---

## 2. 현재 코드에서 확인되는 핵심 사실

### 2.1 현재 inference는 tile-local denoise 후 post-hoc merge 구조다

현재 round/timestep 루프는 사실상 아래와 같다.

```text
for timestep:
  tile별 latent slice 추출
  tile별 noise prediction / scheduler step
  overlap seam sync
  Gaussian merge
  known hard reclamp
```

근거:
- `examples/wanvideo_outpaint/inference/infer_rounds.py:230-253`
  - 각 tile의 latent slice, condition latent, mask, relative position, token role을 batch로 구성한다.
- `examples/wanvideo_outpaint/inference/infer_rounds.py:255-273`
  - 각 tile batch에 대해 `pipe.predict_noise(...)`를 호출한다.
- `examples/wanvideo_outpaint/inference/infer_rounds.py:310-326`
  - timestep 끝에서 `synchronize_overlap_latents -> merge_latent_tiles -> reclamp_known_region` 순서로 canvas를 갱신한다.

즉 **같은 timestep 안에서 tile끼리 직접 attention하거나, full canvas를 전역 메모리로 적극 활용하지 않는다.**

---

### 2.2 text conditioning은 모든 tile에 동일하게 반복된다

근거:
- `examples/wanvideo_outpaint/inference/infer_runtime.py:285-288`
  - `prompt_context = pipe.encode_prompt(args.prompt)`
- `examples/wanvideo_outpaint/inference/infer_rounds.py:266`
  - `context_batch = prompt_context.repeat(len(group), 1, 1)`

즉 현재 inference에서 text는 **tile-aware**하지 않고, 모든 tile이 동일한 text context를 본다.

---

### 2.3 layout conditioning은 tile-aware하다

근거:
- `examples/wanvideo_outpaint/inference/infer_support.py:118-128`
  - tile state는 `condition_token_roles`, `relative_position`, `relative_position_emb`를 가진다.
- `diffsynth/pipelines/wan_video_outpaint_condition_builder.py:108-140`
  - `condition_token_roles = [known, seam, unknown]`
- `diffsynth/models/wan_video_outpaint_attention.py:245-269`
  - layout residual은 role gate `[0.0, 0.5, 1.0]`로 known/seam/unknown에 다르게 적용된다.

즉 현재 구조는:
- layout은 “이 tile이 어디이고 어떤 역할인지”를 알고,
- text는 “장면 전체 설명”을 모든 tile에 동일하게 준다.

이 비대칭은 semantic leakage를 유발하는 강한 원인이다.

---

### 2.4 현재 DiT는 patch-token sequence 기반이며, tile 내부 long-range만 직접 본다

근거:
- `diffsynth/configs/model_configs.py:219-221`
  - current Wan DiT는 `patch_size=[1, 2, 2]`, `num_layers=30`
- `diffsynth/models/wan_video_dit.py:415-416`
  - `Conv3d(..., kernel_size=patch_size, stride=patch_size)`로 patch embedding 수행
- `diffsynth/pipelines/wan_video_outpaint.py:1040-1042`
  - patchify 후 flatten하여 token sequence로 변환
- `diffsynth/pipelines/wan_video_outpaint.py:1055-1066`
  - 모든 block은 현재 token sequence에 대해 순차적으로 적용됨

즉 attention의 long-range는 **현재 tile 내부 token 집합에 대해서만** 직접 적용된다.
같은 timestep 안에서 **옆 tile token과 직접 합의하는 메커니즘은 없다.**

---

### 2.5 layout payload는 이미 “외부 memory token bank”를 운반하는 패턴을 갖고 있다

근거:
- `diffsynth/pipelines/wan_video_outpaint.py:789-845`
  - `build_layout_conditioning_payload(...)`는
    - `layout_tokens_pre_rre`
    - `layout_spatial_fine_tokens`
    - `layout_spatial_coarse_tokens`
    - `layout_spatial_grid_hw`
    - `condition_mask_tokens`
    - `condition_token_roles`
    를 함께 전달한다.
- `diffsynth/models/wan_video_outpaint_layout_encoder.py:503-517`
  - layout encoder는 실제로
    - `layout_spatial_fine_tokens`
    - `layout_spatial_coarse_tokens`
    - `layout_tokens_pre_rre`
    를 반환한다.

즉 이 repo는 이미 **외부 memory token bank를 DiT block으로 넣는 설계 패턴**을 갖고 있다.
이 점은 global canvas memory를 이후에 token bank로 승격시키기 위한 매우 중요한 근거다.

---

### 2.6 학습은 anchor-target pair 중심이다

근거:
- `examples/wanvideo_outpaint/model_training/train_batch.py:224-237`
- `diffsynth/pipelines/wan_video_outpaint_sample_builder.py:519-526`

현재 학습이 직접 푸는 문제는 기본적으로:

```text
anchor를 보고 target tile 하나를 채우는 문제
```

이다.

반면 실제 추론은:

```text
여러 target tile이 하나의 global canvas로 합의하도록 채우는 문제
```

까지 포함한다.

즉 train / infer 사이에는 **global composition gap**이 존재한다.

---

## 3. 현재 실패를 두 종류로 분리해야 한다

현재 관찰되는 실패는 크게 두 축으로 분리하는 것이 정확하다.

### 3.1 Global coherence failure
증상:
- 상단/외곽 large unknown band에서 구조가 붕괴함
- tile 사이 색감/조명/perspective 흐름이 어긋남
- merge 과정에서 noise-like 구조물이 생김

원인 요약:
- tile 간 direct global agreement 부재
- canvas는 결과 저장소이지, 적극적 prior가 아님
- merge는 봉합이지만, 생성 시점의 합의는 아님

### 3.2 Semantic leakage / duplication
증상:
- anchor 안에 있어야 할 사람/손/물체가 바깥 tile에 다시 등장함

원인 요약:
- text는 모든 tile에 글로벌하게 동일 반복
- layout은 tile-aware라 geometry만 다름
- 결과적으로 각 tile이 동일 prompt를 서로 다른 위치에서 독립 해석함

이 두 실패는 서로 연결되어 있지만, **동일한 기법 하나로 완전히 해결되지는 않는다.**

---

## 4. 설계 목표

### 4.1 필수 목표
1. **VRAM-efficient tiled inference 유지**
2. **global canvas coherence 회복**
3. **anchor-owned semantic leakage 억제**
4. **source known region 절대 보존**
5. **현 checkpoint와 최대한 호환되는 inference-first 개선**
6. **필요 시 이후 adapter / gate tuning으로 확장 가능해야 함**

### 4.2 비목표
- full-canvas full-attention으로 전면 전환
- backbone 교체
- 첫 단계부터 대규모 retraining 전제

---

## 5. 최종 설계 이름

# HCMDI: Hierarchical Canvas-Memory DiT Inference

핵심 축은 다음 네 가지다.

1. **Frontier-based generation**
2. **Canvas memory as active prior**
3. **Region-aware semantic guidance**
4. **Failure-aware merge / rescue**

---

## 6. 핵심 설계 원칙

### 원칙 1 — global canvas는 passive buffer가 아니라 active scene memory여야 한다
현재 `canvas_latents`는 사실상 결과를 모아두는 버퍼다.
새 설계에서는 이를 **다음 tile들이 따라야 하는 global state**로 승격시킨다.

### 원칙 2 — tile generation과 global coherence의 역할을 분리한다
- tile DiT: detail / texture / local structure 생성
- canvas prior: 색감 / 조명 / 큰 구조 / perspective 정렬
- known reclamp: source 진실 보존

### 원칙 3 — semantic guidance는 region-aware해야 한다
배경 continuation용 scene semantics와, anchor 내부 existing entity semantics를 같은 세기로 모든 tile에 뿌리면 안 된다.

### 원칙 4 — merge는 평균이 아니라 state update여야 한다
merge는 단순히 tile들을 평균내는 단계가 아니라,
**현재 timestep의 global canvas state를 갱신하는 단계**여야 한다.

---

## 7. 새로운 추론 상태(state) 정의

## 7.1 `RoundCanvasState`
각 round / timestep마다 유지할 핵심 상태는 다음과 같다.

### A. `canvas_latents`
현재 timestep의 full latent canvas.

### B. `known_mask_latents`
source/known truth 영역.

### C. `provenance_map`
각 위치가 어디서 왔는지 추적한다.

권장 provenance class:
- `source_known`
- `previous_round_generated_seed`
- `current_round_generated`

### D. `canvas_confidence_map`
현재 canvas에서 각 위치의 신뢰도.

### E. `canvas_lowfreq_latents`
현재 merged canvas의 저주파 요약.

### F. `canvas_global_tokens`
현재 canvas의 coarse token bank.

---

## 8. 설계 핵심 1 — Frontier-based generation

현재는 tile들이 거의 동등하게 처리된다.
이를 **source에서 바깥으로 나가는 순차 확장**으로 바꿔야 한다.

## 8.1 개념
각 round의 tile을 **frontier depth**로 나눈다.

- **Band 0**: known/source와 직접 맞닿은 tile
- **Band 1**: Band 0 바깥 tile
- **Band 2**: 더 바깥 tile
- ...

즉 round 내부에서도 **안쪽에서 바깥으로** 생성이 진행된다.

## 8.2 목적
known/source와 가까운 tile은 조건이 강하고 더 안정적이다.
이 tile들을 먼저 생성/반영하면, 바깥 tile은 더 안정적인 global state를 참고할 수 있다.

## 8.3 새로운 timestep 루프 개념
현재:

```text
for timestep:
  모든 tile denoise
  sync
  merge
  reclamp
```

제안:

```text
for timestep:
  global state 업데이트
  for frontier_band in near_to_far:
    band tile denoise
    band partial sync
    band partial merge
    band partial reclamp
    global state lightweight refresh
  final consensus correction
  final known hard reclamp
```

즉 inference 자체가 **spatially sequential**해진다.

---

## 9. 설계 핵심 2 — Region-aware semantic guidance

현재의 핵심 문제는 text가 모든 tile에 동일하게 반복된다는 점이다.

## 9.1 semantic context 분리
최소 두 계층으로 분리한다.

### 1) `scene/background context`
배경 continuation, 조명, 분위기, 공간, 재질, 큰 구조

예:
- sky
- room background
- street continuation
- lighting
- atmosphere
- wall / building continuation

### 2) `anchor-owned entity context`
anchor 내부에 이미 있는 객체/사람/신체/의상

예:
- man
- woman
- hand
- face
- body
- clothes

---

## 9.2 inference-only 구현 철학
기존 코드도 이미 positive / negative prompt를 별도로 encoding하고 CFG로 섞는 구조를 갖고 있다.
근거:
- `examples/wanvideo_outpaint/inference/infer_rounds.py:277-289`

이 패턴을 확장해서 다음 형태로 가져간다.

### 제안: multi-context semantic guidance
각 tile에 대해 최소 두 컨텍스트를 만든다.

- `context_scene`
- `context_full`

그 후 tile마다:

```text
noise_scene = predict_noise(context_scene)
noise_full  = predict_noise(context_full)

noise_pred = noise_scene + alpha_entity(tile, timestep) * (noise_full - noise_scene)
```

### 의미
- `alpha_entity`가 작으면 배경 continuation 쪽으로 감
- `alpha_entity`가 크면 anchor entity continuation을 허용함

즉 **tile 위치와 timestep에 따라 entity semantics를 guidance scale 수준에서 제어**한다.

---

## 9.3 `alpha_entity(tile, t)` 설계 원칙
- anchor boundary 근처: continuation 필요 가능성 있으므로 중간~높음
- far unknown tile: object duplication 위험이 높으므로 낮음
- 초반 timestep: 낮음
- 중반 timestep: continuation이 필요한 경우 중간
- 후반 timestep: 다시 낮음

즉 entity leakage를 강하게 억제하되, 정말 continuity가 필요한 자리만 허용한다.

---

## 10. 설계 핵심 3 — Canvas memory를 global token bank로 승격

이 부분이 가장 **DiT-native**한 설계다.

현재 repo는 이미 layout token bank를 payload로 전달한다.
따라서 global canvas도 단순 latent image가 아니라 **coarse token memory**로 요약해 DiT가 참고하게 하는 것이 자연스럽다.

## 10.1 `canvas_global_tokens`
현재 timestep의 `canvas_latents`에서 생성한 coarse token bank.

### 생성 개념
1. `canvas_latents`에서 spatial / temporal low-pass 수행
2. downsampled canvas 구성
3. patchify 또는 projection into DiT hidden dim
4. pooling으로 token 수 축소
5. `[B, N_global, C]` 형태의 global token bank 구성

## 10.2 근거
현재 payload 시스템은 이미 아래를 운반한다.
- `layout_tokens_pre_rre`
- `layout_spatial_fine_tokens`
- `layout_spatial_coarse_tokens`
- `layout_spatial_grid_hw`

즉 **외부 token memory를 DiT로 넣는 설계 패턴 자체는 이미 코드베이스 안에 있다.**

---

## 11. 설계 핵심 4 — Confidence-aware merge

현재 merge는 Gaussian weight 기반 평균과 overlap seam sync 중심이다.
이는 continuity를 부드럽게 만들 수는 있지만, **어떤 tile을 더 믿을 것인가**를 충분히 반영하지 못한다.

## 11.1 최종 merge weight
권장 개념식:

```text
w_final = w_gaussian * w_source_proximity * w_overlap_agreement * w_provenance
```

### `w_gaussian`
기존 spatial blending 안정성 유지

### `w_source_proximity`
source/known와 가까울수록 신뢰도 증가

### `w_overlap_agreement`
같은 위치를 예측한 다른 tile들과 더 비슷하면 신뢰도 증가

### `w_provenance`
- source 직접 유래: strongest
- previous round generated seed: medium
- current weak generated area: lower

---

## 12. 설계 핵심 5 — Low-frequency canvas consensus

이는 merge 이후, timestep의 global state를 정렬하는 단계다.

## 12.1 목적
- tile DiT는 local detail을 담당
- consensus는 global low-frequency 흐름을 담당

## 12.2 적용 원칙
- known 영역에는 적용하지 않음
- unknown 중심으로 적용
- low-frequency band에만 적용
- weak blend여야 함
- timestep별 bell-shape schedule 권장

## 12.3 권장 스케줄
- 초반 timestep: 매우 약하게
- 중반 timestep: 가장 강하게
- 후반 timestep: 다시 약하게

이유:
- 초반은 canvas 자체가 아직 noisy하여 신뢰도가 낮음
- 후반은 detail refinement 단계라 과도한 consensus가 oversmoothing 유발

---

## 13. 설계 핵심 6 — Collapse detection / rescue

현재 문제는 seam drift만이 아니라, 일부 tile의 **catastrophic collapse**도 포함한다.

## 13.1 failure detector 후보
- overlap disagreement 과도
- 인접 tile 대비 latent variance / norm 급증
- high-frequency energy 급증
- source continuity 급파손
- frame-to-frame temporal incoherence 급증

## 13.2 rescue policy
망가진 tile은 전체와 동일하게 취급하지 않는다.

권장 rescue 조치:
- `alpha_entity` 감소
- `beta_canvas` 또는 global prior weight 증가
- anchor layout weight 증가
- more conservative blend 적용
- 필요시 local rerun 또는 local correction step 수행

즉 **rescue mode는 global pipeline의 일부로 설계**해야 한다.

---

## 14. 최종 block-level target design

## 14.1 current-compatible inference-first path
첫 단계에서는 checkpoint 호환성을 우선한다.

- 기존 sequential LayoutAttn path 유지
- text는 multi-context guidance로 외부에서 제어
- timestep / frontier-band 끝마다 global consensus와 confidence-aware merge 적용
- global canvas token은 우선 optional memory bank로 도입

즉 **block 내부를 즉시 크게 바꾸기보다, inference orchestration과 conditioning policy를 먼저 DiT스럽게 바꾼다.**

---

## 14.2 이상적인 DiT-native target block
장기적으로 가장 자연스러운 DiT block 순서는 다음이다.

```text
Self-Attn
→ AnchorLayoutAttn
→ TextGuidanceAttn
→ GlobalCanvasAttn
→ FFN
```

### 순서 rationale
- **Self-Attn**: 현재 tile 내부 구조 정리
- **AnchorLayoutAttn**: anchor-derived geometry / structure 정렬
- **TextGuidanceAttn**: semantic proposal 주입
- **GlobalCanvasAttn**: 전체 scene coherence로 semantic proposal 재정렬
- **FFN**: 최종 비선형 조정

핵심은 다음이다.

> text가 local semantic proposal을 만든 뒤,
> global canvas memory가 그것이 현재 scene 전체와 맞는지 다시 눌러주는 역할을 해야 한다.

이 순서는 현재처럼 text가 사실상 강한 global semantic override로 작동하는 구조보다 더 안정적이다.

---

## 15. 최종 inference 알고리즘

## 15.1 round 초기화
1. source clip을 current round canvas에 배치
2. round anchor encode 1회 수행
3. tile graph 생성
4. frontier depth 계산
5. text contexts 준비
   - `context_full`
   - `context_scene`
   - optional `context_anchor_entities`

---

## 15.2 각 timestep

### Step A — global state update
- `canvas_latents`
- `canvas_lowfreq_latents`
- `canvas_global_tokens`
- `canvas_confidence_map`
- provenance map refresh

### Step B — frontier band 순차 처리
각 band에 대해:
1. tile latent slice 추출
2. tile policy 계산
   - `alpha_entity`
   - `beta_canvas`
   - rescue flag
3. anchor layout payload 구성
4. semantic guidance 실행
   - `noise_scene`
   - `noise_full`
   - tile-aware blend
5. tile denoise
6. band-level partial sync / merge / reclamp
7. global state lightweight refresh

### Step C — timestep finalization
- confidence-aware merge finalize
- low-frequency canvas consensus blend
- known hard reclamp

---

## 16. 왜 이 설계가 DiT-native한가

이 설계는 단순한 post-processing enhancement가 아니다.
다음 네 측면에서 기존 구조보다 훨씬 DiT스럽다.

1. **global state를 token memory로 요약한다**
2. **semantic guidance를 tile-aware하게 routing한다**
3. **frontier scheduling으로 scene state를 점진적으로 전파한다**
4. **merge를 state update로 재해석한다**

즉 이는 단순히 “tile 결과를 더 잘 붙이는” 방식이 아니라,

> **tile-local token generation + global canvas memory + region-aware semantics**

으로 inference 자체를 다시 정의하는 것이다.

---

## 17. 대안 비교

## 대안 1 — overlap 증가 + seam sync 강화
### 장점
- 구현 단순

### 한계
- semantic leakage 문제 해결 불가
- tile collapse 문제 해결 불가
- global structure drift 해결 불가

---

## 대안 2 — full global attention
### 장점
- 전역 합의 직접적

### 한계
- tiled inference의 VRAM 효율 상실
- production practicality 저하

---

## 대안 3 — low-frequency consensus만 추가
### 장점
- training-free
- 비교적 안정적

### 한계
- global coherence는 개선 가능하나,
- anchor-owned semantic leakage는 충분히 못 잡음

---

## 선택안 — HCMDI
### 이유
- coherence 축 해결
- semantic routing 축 해결
- failure rescue 축 포함
- current payload pattern을 재사용 가능
- inference-first로 시작 가능

---

## 18. 구현 단계 제안

## Phase 1 — current checkpoint 호환, inference-only 개선
우선순위:
1. frontier-based band scheduling
2. scene/full multi-context semantic guidance
3. confidence-aware merge
4. unknown-only low-frequency canvas consensus
5. collapse detector + rescue path

목표:
- retraining 없이 inference 구조를 DiT스럽게 정렬
- 현재 checkpoint로 실험 가능

---

## Phase 2 — DiT-native canonical upgrade
다음 단계:
6. `canvas_global_tokens` 도입
7. `GlobalCanvasAttn` seam 추가
8. 필요 시 lightweight adapter / gate tuning

목표:
- global canvas memory를 DiT 내부에서 직접 attention
- full attention 없이도 stronger global agreement 확보

---

## 19. 성공 기준

## 19.1 정량 기준
1. known region drift 거의 0
2. overlap disagreement 감소
3. seam artifact score 감소
4. collapse rate 감소
5. semantic duplication rate 감소
6. temporal flicker 감소

## 19.2 정성 기준
- 상단/외곽 band가 자연스러운 background continuation처럼 보여야 함
- anchor 내부 인물이 바깥 tile에서 복제되지 않아야 함
- merge가 “붙인 느낌”보다 “원래 한 장면이었던 느낌”에 가까워야 함

---

## 20. ADR 요약

### Decision
현재 outpaint inference를 **HCMDI (Hierarchical Canvas-Memory DiT Inference)** 방향으로 재설계한다.

### Drivers
- current DiT infer는 tile-local generation은 강하지만 global agreement가 약함
- text global repeat가 semantic leakage를 유발함
- full attention은 VRAM 목표와 충돌함
- current code already supports external token-memory payload patterns

### Alternatives considered
- stronger overlap / seam sync only
- full global attention
- pure low-frequency consensus only

### Why chosen
- tiled VRAM efficiency 유지
- current repo structure와 잘 맞음
- coherence와 leakage를 동시에 다룸
- inference-first로 시작 가능
- 이후 DiT-native token memory로 확장 가능

### Consequences
- inference scheduler 복잡도 증가
- throughput 일부 감소 가능
- 그러나 구조적 quality ceiling이 크게 올라갈 가능성이 높음

---

## 21. 최종 요약

현재 필요한 것은 “tile을 더 잘 생성하는 방법” 하나가 아니라,

1. **round 전체가 하나의 scene state를 공유하도록 만들고**
2. **그 state를 global canvas memory로 유지하며**
3. **text semantics를 tile마다 다르게 routing하고**
4. **merge를 state update로 해석하는 inference**

를 설계하는 것이다.

즉 앞으로의 canonical DiT inference는:

```text
frontier-based generation
+ canvas memory as active prior
+ region-aware semantic guidance
+ confidence-aware state update
+ collapse rescue
```

의 조합으로 가는 것이 가장 논리적이다.
