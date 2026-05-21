# Wan Video Outpaint 추론 흐름 상세 정리

## 0. 이 문서가 설명하는 범위

이 문서는 `diffsynth` repo 안의 **Wan Video Outpaint 추론 경로**를 실제 코드 기준으로 정리한다.

특히 다음 질문에 답하는 것이 목표다.

1. 입력 영상이 들어오면 **어떤 단계로 처리되는가**
2. round / tile 구조에서 **무엇을 공유하고 무엇을 따로 계산하는가**
3. timestep 루프 안에서 **실제로 어떤 순서로 모델이 돈 뒤 결과를 합치는가**

중심 경로:

- 추론 CLI: `examples/wanvideo_outpaint/inference/infer.py`
- 추론 런타임: `examples/wanvideo_outpaint/inference/infer_runtime.py`
- round/tile 엔진: `examples/wanvideo_outpaint/inference/infer_rounds.py`
- 공통 파이프라인: `diffsynth/pipelines/wan_video_outpaint.py`
- geometry helper: `diffsynth/pipelines/wan_video_outpaint_geometry.py`
- layout attention / DiT block:
  `diffsynth/models/wan_video_outpaint_attention.py`,
  `diffsynth/models/wan_video_dit.py`

---

## 1. 먼저 한 줄로 보면

추론은 크게 이렇게 흐른다.

`source video clip 추출 -> 모델/체크포인트 로드 -> round canvas 계획 -> 현재 round에서 source를 캔버스 중앙에 배치 -> round anchor 1회 encode -> tile별 known/unknown/token-role/relative-position 준비 -> timestep마다 tile-wise denoise -> overlap seam sync -> Gaussian merge -> known region reclamp -> VAE decode -> 다음 round 또는 최종 export`

이 문장을 조금 더 직관적으로 바꾸면:

- **큰 화면 전체를 한 번에 attention 하지 않고**
- **round 단위로 캔버스를 키워 가면서**
- **tile 단위로 나눠 생성하되**
- **모든 tile이 같은 anchor layout을 공유**

하는 구조다.

---

## 2. 추론은 어디서 시작되는가

핵심 파일:

- `examples/wanvideo_outpaint/inference/infer.py`
- `examples/wanvideo_outpaint/inference/infer_runtime.py`

CLI 입력은 대략 다음을 받는다.

- source video
- prompt
- output path
- SAM checkpoint
- optional outpaint checkpoint

`infer_runtime.py`가 실제 실행을 잡으며,
여기서 중요한 일은 아래 순서로 일어난다.

1. source video 정보 probe
2. contiguous clip decode
3. Wan pipeline + outpaint branch 구성
4. optional fine-tuned checkpoint 로드
5. geometry / canvas / tile 설정
6. prompt encode
7. round loop 실행
8. 최종 영상 저장

---

## 3. source video는 처음에 어떻게 처리되는가

### 3.1 contiguous clip 추출

추론도 학습과 비슷하게, 먼저 원본 영상에서 **연속 프레임 clip**을 꺼낸다.

즉 모델은 영상 파일 전체를 한 번에 보는 것이 아니라,  
현재 outpainting할 **고정 길이 clip**을 대상으로 동작한다.

### 3.2 모델과 체크포인트를 준비한다

이 단계에서:

- stock Wan video pipeline을 로드하고
- outpaint layout branch를 붙이고
- SAM encoder를 준비하고
- optional checkpoint를 로드한다.

즉 구조적으로는:

- 기본 생성 능력은 Wan backbone이 담당하고
- outpaint 특화된 layout conditioning은 추가 branch가 담당

한다고 보면 된다.

---

## 4. 왜 round가 필요한가

핵심 파일:

- `examples/wanvideo_outpaint/inference/infer_runtime.py`
- `diffsynth/pipelines/wan_video_outpaint_geometry.py`

추론에서 중요한 점은, 최종 결과 해상도가 클 수 있다는 것이다.

예를 들어 source보다 더 큰 canvas로 outpaint해야 하면,
이를 한 번에 거대한 latent로 처리하는 대신 **여러 round로 점진적으로 확장**한다.

즉 round는 쉽게 말해:

- “이번 단계에서는 이 정도 캔버스까지 확장하자”

라는 중간 목표다.

예를 들면:

1. 첫 round: source 주변만 조금 넓힘
2. 다음 round: 더 넓힘
3. 마지막 round: 최종 export 크기까지 도달

이런 식이다.

이 방식의 장점은:

- VRAM 부담을 줄이고
- 매 round마다 현재 결과를 다음 round의 known seed로 쓸 수 있다는 점이다.

---

## 5. round가 시작될 때 실제로 하는 일

핵심 파일:

- `examples/wanvideo_outpaint/inference/infer_rounds.py`
- `diffsynth/pipelines/wan_video_outpaint.py`

### 5.1 current video를 현재 canvas 중앙에 배치

현재 round가 시작되면 먼저 현재 video를 **round canvas** 안에 넣는다.

결과적으로 생기는 것은:

- `canvas_video`
- `known_mask_video`
- `anchor_rect`

직관적으로:

- `canvas_video`: 지금 round에서 사용할 전체 작업 캔버스
- `known_mask_video`: 현재 이미 알고 있는 영역 표시
- `anchor_rect`: 이번 round의 기준 reference 영역

즉 round 시작 시점부터 이미

- 전체 캔버스 중 어느 부분이 known인지
- 어느 부분이 앞으로 생성 대상인지

가 명확해진다.

### 5.2 왜 anchor_rect를 따로 잡는가

이 구현은 tile마다 anchor를 다시 새로 뽑지 않는다.

대신 **round 전체를 대표하는 anchor**를 먼저 잡고,
그 anchor에서 layout source를 한 번만 만든다.

즉 anchor_rect는

- “이번 round 전체가 공통으로 참고할 기준 장면”

에 가깝다.

---

## 6. 이 구현에서 가장 중요한 공유 구조: round당 anchor encode 1회

핵심 파일:

- `examples/wanvideo_outpaint/inference/infer_rounds.py`

`build_round_static_state()`는 round 시작 시
anchor crop을 가져와 layout encoder를 **한 번만** 돌린다.

그 결과는 `SharedLayoutSource` 형태로 잡힌다.

이것이 의미하는 바는 매우 크다.

### 6.1 round 안에서 tile들이 공유하는 것

같은 round 안의 모든 tile은 기본적으로 아래를 공유한다.

- 같은 `anchor_video`
- 같은 `layout_tokens_pre_rre`
- 같은 anchor 기반 spatial layout source

즉 tile A와 tile B가 서로 다른 위치를 생성하더라도,
“이번 round에서 참고할 장면의 구조적 기준”은 같다.

### 6.2 round 안에서 tile마다 달라지는 것

tile별로 다시 따로 계산되는 것은 아래다.

- `condition_latents`
- `condition_mask_latents`
- `unknown_mask_latents`
- `condition_mask_tokens`
- `condition_token_roles`
- `relative_position`
- `relative_position_emb`

즉 모든 tile이 같은 anchor layout을 보더라도,

- 각 tile의 위치가 다르고
- known / unknown 비율이 다르고
- seam 위치가 다르기 때문에

tile마다 **layout을 참조하는 방식 자체는 달라질 수 있다**.

---

## 7. “무엇을 공유하고, 무엇은 공유하지 않는가?”

이 질문에 답하면 전체 추론 구조가 거의 다 이해된다.

### 7.1 공유되는 것

같은 round 안에서 공유되는 것:

- anchor 기반 layout source
- prompt context
- DiT 파라미터
- scheduler의 현재 timestep

즉 round 내부 tile들은  
“공통 교과서”를 공유한다고 보면 된다.

### 7.2 공유되지 않는 것

tile마다 다른 것:

- 현재 tile의 latent slice
- 현재 tile의 known/unknown mask
- 현재 tile의 relative position
- 현재 tile의 token role
- 현재 tile의 denoise 결과

즉 각 tile은 같은 reference를 보되,  
**자기 자리에서 자기 문제를 푸는 구조**다.

### 7.3 이 구현이 일부러 하지 않는 공유

현재 구현은 일부러 다음을 하지 않는다.

- full global canvas attention
- generated neighbor tile memory bank
- tile 간 직접 cross-attention memory 공유

이것은 중요한 설계 선택이다.

즉 이 경로는

- 메모리를 크게 늘리는 전역 attention 대신
- **anchor 기반 layout 공유 + tile-wise 생성 + merge**

전략을 택한다.

---

## 8. tile별 static state는 왜 미리 계산하는가

`build_round_static_state()`는 추론 전에 tile별 조건을 미리 정리한다.

이렇게 하는 이유는 timestep마다 아래 작업을 반복할 것이기 때문이다.

- 현재 tile은 known이 어디인지
- unknown이 어디인지
- anchor 대비 상대 위치가 어떤지
- layout gate를 어떻게 줘야 하는지

즉 “tile의 신분증” 같은 정보를 미리 만들어 두는 셈이다.

이 덕분에 timestep loop 안에서는

- 현재 latent slice를 뽑고
- static state를 붙이고
- 바로 denoise

하는 구조가 된다.

---

## 9. timestep 루프 안에서 실제로 무슨 일이 일어나는가

핵심 파일:

- `examples/wanvideo_outpaint/inference/infer_rounds.py`

이 부분이 추론의 심장이다.

### 9.1 round 시작 시 full canvas latent 초기화

round 초기에:

1. known canvas를 VAE encode한다.
2. 같은 shape의 `canvas_latents`를 noise로 초기화한다.

즉 시작 상태는

- known 부분은 clean latent 기준이 있고
- unknown 부분은 noisy latent 상태

가 된다.

### 9.2 timestep마다 tile latent를 잘라온다

현재 timestep에 들어가면 각 tile은
full `canvas_latents`에서 자기 위치에 해당하는 latent slice를 가져온다.

즉 tile은 전역 캔버스를 직접 전부 보는 것이 아니라,  
**자기 영역의 현재 latent 상태만** 읽는다.

### 9.3 known clean + unknown noisy 조합

각 tile에서 모델 입력은 학습 때와 같은 규칙을 따른다.

- known 영역: clean condition latent
- unknown 영역: 현재 noisy latent

즉 개념적으로:

`model_latents = known clean condition + unknown current noisy latent`

가 된다.

이 때문에 추론도 학습과 같은 방식으로

- known은 지키고
- unknown만 점점 복원

하는 흐름을 유지한다.

### 9.4 token timestep map도 tile마다 만든다

`condition_mask_tokens`를 이용해 tile별 `token_timestep_map`을 만든다.

직관은 학습과 같다.

- known token timestep = 0
- unknown token timestep = 현재 timestep

즉 timestep embedding마저 token별로 차등 적용된다.

### 9.5 layout payload 조립

그 다음 round-shared layout source와 tile-specific geometry를 합쳐서
`layout_dit_input`을 만든다.

즉 payload는 아래 두 종류 정보의 결합이다.

#### 공통

- anchor에서 뽑은 layout token
- shared layout source

#### tile별

- `relative_position`
- `relative_position_emb`
- `condition_mask_tokens`
- `condition_token_roles`

즉 “참고할 장면은 같지만, 각 tile의 자리와 역할은 다르다”가
이 payload에 그대로 들어 있다.

### 9.6 DiT로 noise prediction

그 다음 `pipe.predict_noise(...)`가 호출된다.

내부에서는 결국 `model_fn_wan_video_outpaint()`를 타고,
각 block에서 아래 순서를 반복한다.

`Self-Attn -> LayoutAttn -> Text-Attn -> FFN`

즉 추론 중에도 block 구조는 학습과 완전히 같은 철학을 유지한다.

### 9.7 CFG가 있으면 positive / negative 둘 다 돈다

negative prompt가 있고 `cfg_scale != 1`이면

- positive prediction
- negative prediction

을 따로 구한 뒤 CFG를 적용한다.

즉 이 부분은 일반적인 conditional generation과 유사하다.

---

## 10. DiT 안에서 토큰끼리 어떻게 정보를 주고받는가

이 부분은 학습 문서와 연결되는 핵심 설명이다.

### 10.1 Self-Attn: 현재 tile 내부 query token끼리 공유

현재 tile의 query token들은 self-attention에서 서로 본다.

즉 tile 내부의 2D/3D 구조 정보는 먼저 여기서 섞인다.

이 단계는 쉽게 말해:

- “내 tile 안에서 서로 문맥을 맞추는 단계”

다.

### 10.2 LayoutAttn: anchor memory를 공유 reference로 사용

그 다음 LayoutAttn에서는
현재 tile query token 전체가 **같은 anchor-derived layout memory**를 참조한다.

즉 tile 내부 모든 query token이 공통 reference를 본다는 뜻이다.

하지만 완전히 똑같이 보는 것은 아니다.

왜냐하면:

- query 위치가 다르고
- relative position이 다르고
- token role이 다르기 때문이다.

즉 공유는 하되, **참조 강도와 참조 방향은 토큰마다 다를 수 있다**.

### 10.3 known / seam / unknown별 차등 반영

LayoutAttn은 role gate를 사용해서

- known token에는 layout 영향 약하게
- seam token에는 중간 정도
- unknown token에는 강하게

들어가게 만든다.

즉 source 영역을 불필요하게 흔들지 않으면서,
새로 채워야 할 곳에는 reference를 세게 주는 구조다.

### 10.4 모든 block에서 같은 layout source를 반복 사용

한 timestep 안에서도 `layout_dit_input`은
한 block만 쓰고 버리는 정보가 아니다.

같은 tile에 대해 준비한 layout payload가
block 1부터 마지막 block까지 반복해서 들어간다.

즉 query token이 깊어질수록:

- 현재 tile 내부 문맥은 self-attention으로 다시 정리되고
- anchor reference는 layout-attention으로 다시 주입되고
- text 조건도 계속 반영

되는 식으로 refinement가 누적된다.

---

## 11. 이 구현에서 “tile 간 직접 attention”이 없는 이유를 감각적으로 이해하기

처음 보면 이런 궁금증이 생길 수 있다.

> 타일이 여러 개면, 타일끼리도 직접 attention해야 더 좋지 않을까?

그럴 수는 있지만, 현재 구현은 그렇게 하지 않는다.

대신 다음 전략을 쓴다.

1. **anchor layout을 round 전체가 공유**
2. **각 tile은 자기 자리에서만 denoise**
3. **overlap 구간은 seam sync로 맞춤**
4. **최종 latent는 Gaussian merge로 섞음**
5. **known region은 다시 reclamp**

즉 현재 구조는

- tile끼리 직접 머리를 맞대는 구조가 아니라
- 모두가 같은 anchor reference를 보고
- 마지막에 경계와 합성 단계에서 조정되는 구조

라고 이해하면 된다.

---

## 12. denoise 결과를 다시 전역 캔버스로 합치는 과정

핵심 파일:

- `diffsynth/pipelines/wan_video_outpaint.py`

tile denoise가 끝났다고 바로 최종 canvas가 되는 것은 아니다.

그 결과를 합치는 후처리가 매우 중요하다.

### 12.1 seam synchronization

먼저 겹치는(overlap) 영역에서 tile 간 latent를 조정한다.

이 단계의 목적은:

- 경계가 튀는 현상 감소
- overlap 영역의 합의된 latent 형성

이라고 보면 된다.

즉 full global attention은 안 하지만,
**겹치는 부분만 국소적으로 정렬**해 준다.

### 12.2 Gaussian merge

그 다음 여러 tile의 latent를 Gaussian weight로 누적해서 합친다.

직관적으로는:

- tile 중심부는 더 신뢰하고
- 가장자리 겹침은 더 부드럽게 섞는다

는 전략이다.

이것이 tile stitching을 꽤 안정적으로 만든다.

### 12.3 known region reclamp

마지막으로 known latent 영역은 다시 덮어쓴다.

왜냐하면 여러 tile 결과를 merge하다 보면,
원래 source에서 유지되어야 할 부분도 미세하게 흔들릴 수 있기 때문이다.

즉 reclamp는

- “생성은 생성대로 하되,
  이미 알고 있던 영역은 다시 정확히 고정”

하는 안전장치다.

---

## 13. round가 끝나면 무엇이 나오는가

round의 timestep이 모두 끝나면:

1. `canvas_latents`를 VAE decode
2. video로 변환
3. 이것을 다음 round의 `current_video`로 사용

즉 각 round의 출력은 단순한 중간 파일이 아니라,
**다음 round의 known seed 역할**도 한다.

최종 round가 끝나면:

1. internal canvas를 export 규칙에 맞게 crop
2. `save_video_ffmpeg()`로 저장
3. summary JSON 기록

즉 최종 산출물은 보통:

- outpainted video
- summary metadata

가 된다.

---

## 14. 실제 흐름을 아주 단순한 비유로 보면

이 추론 구조는 아래와 비슷하다.

### 14.1 round

큰 벽화를 한 번에 다 그리지 않고,
먼저 작은 영역부터 완성한 뒤 점점 바깥으로 넓혀 간다.

### 14.2 tile

한 명이 벽 전체를 동시에 그리는 게 아니라,
작업 구역을 여러 칸으로 나눠 각 칸을 순서대로 다듬는다.

### 14.3 shared anchor

모든 작업자는 같은 원본 스케치를 책상 옆에 놓고 본다.

### 14.4 relative position

하지만 각 작업자는 자기 칸이 벽의 왼쪽인지 오른쪽인지,
위쪽인지 아래쪽인지 알고 작업한다.

### 14.5 seam sync + merge

작업이 끝난 뒤 경계가 어색한 곳은 맞춰 주고,
겹치는 부분은 자연스럽게 블렌딩한다.

이 비유로 보면 왜 이 구현이

- global full attention 없이도
- shared reference를 유지하며
- tile-wise 생성이 가능한지

감이 잡힌다.

---

## 15. 코드를 읽을 때 따라가면 좋은 순서

추론 흐름을 실제 코드로 다시 따라가고 싶다면 아래 순서가 가장 보기 쉽다.

1. `examples/wanvideo_outpaint/inference/infer.py`
2. `examples/wanvideo_outpaint/inference/infer_runtime.py`
3. `examples/wanvideo_outpaint/inference/infer_rounds.py`
   - `build_round_static_state`
   - `run_round`
4. `diffsynth/pipelines/wan_video_outpaint.py`
   - `build_layout_conditioning_payload`
   - `predict_noise`
   - `fit_video_inside_canvas`
   - `generate_tile_windows`
   - `merge_latent_tiles`
   - `synchronize_overlap_latents`
   - `reclamp_known_region`
5. `diffsynth/models/wan_video_dit.py`
6. `diffsynth/models/wan_video_outpaint_attention.py`

---

## 16. 최종 핵심 요약

이 repo의 Wan Video Outpaint 추론은 단순히
“입력 영상 -> 모델 한 번 호출 -> 출력 영상”
이 아니다.

실제로는:

1. **입력 clip을 round 단위 캔버스 확장 문제로 바꾸고**
2. **round마다 anchor layout을 한 번만 인코딩한 뒤**
3. **모든 tile이 그 anchor reference를 공유하며**
4. **tile별 relative position / token role에 맞게 denoise하고**
5. **overlap sync + Gaussian merge + known reclamp로 결과를 안정화**

하는 구조다.

토큰 공유 관점에서 가장 중요한 한 문장만 남기면 이렇다.

> 같은 round 안의 모든 tile은 공통 anchor에서 추출한 같은 layout source를 공유하지만, 각 tile은 자신의 위치(relative position), mask, token role에 따라 그 reference를 서로 다르게 사용하며, 최종적으로는 직접적인 전역 attention 대신 seam synchronization과 Gaussian merge를 통해 하나의 캔버스로 합쳐진다.
