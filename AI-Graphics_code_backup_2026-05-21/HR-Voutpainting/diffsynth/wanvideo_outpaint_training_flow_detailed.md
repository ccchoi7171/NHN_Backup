# Wan Video Outpaint 학습 흐름 상세 정리

## 0. 이 문서가 설명하는 범위

이 문서는 `diffsynth` repo 안의 **Wan Video Outpaint 학습 경로**를 실제 코드 기준으로 풀어서 설명한다.

특히 아래 3가지를 쉽게 이해하는 것이 목표다.

1. **입력 영상 샘플이 어떻게 가공되는가**
2. **토큰이 어디서 만들어지고, 서로 무엇을 공유하는가**
3. **Wan DiT의 각 블록에서 실제로 어떤 순서로 attention이 일어나는가**

문서 기준 경로:

- 학습 진입점: `examples/wanvideo_outpaint/model_training/`
- 공통 파이프라인: `diffsynth/pipelines/wan_video_outpaint.py`
- 샘플/조건 구성: `diffsynth/pipelines/wan_video_outpaint_sample_builder.py`
- latent/token 구성: `diffsynth/pipelines/wan_video_outpaint_condition_builder.py`
- layout stack:  
  `diffsynth/models/wan_video_outpaint_layout_encoder.py`  
  `diffsynth/models/wan_video_outpaint_rre.py`  
  `diffsynth/models/wan_video_outpaint_attention.py`
- DiT block: `diffsynth/models/wan_video_dit.py`

---

## 1. 먼저 한 줄로 보면

학습은 크게 이렇게 흐른다.

`raw video clip -> anchor/target pair 생성 -> target/condition을 latent로 변환 -> known/seam/unknown token 역할 생성 -> anchor에서 layout memory 추출 -> noisy target과 known condition을 합쳐 DiT 입력 구성 -> 30개 DiT block에서 Self/Layout/Text attention 반복 -> unknown 영역 위주 loss 계산`

즉 이 구조의 핵심은,

- **target 전체를 그냥 한 번에 복원하는 것**이 아니라
- **known 영역은 최대한 고정하고**
- **unknown 영역만 채우도록**
- DiT 안에 **layout memory를 참고시키는 방식**

이라고 보면 된다.

---

## 2. 학습 입력은 어디서 시작되는가

학습 CLI는 `examples/wanvideo_outpaint/model_training/train.py`이고,  
실제 루프는 `train_runtime.py`가 잡는다.

데이터를 실제 학습 샘플로 바꾸는 입구는 대략 아래 순서다.

1. CSV row를 읽는다.
2. source video에서 **연속 프레임 clip**을 뽑는다.
3. clip 안에서
   - anchor window
   - target window
   를 정한다.
4. 이 둘을 바탕으로 outpaint 학습용 sample을 만든다.

여기서 중요한 점은 **현재 학습 계약이 anchor-target pair 기반**이라는 점이다.

즉 학습 샘플 하나는 개념적으로 아래와 같다.

- **anchor**: 이미 알고 있는 기준 영역
- **target**: 실제로 모델이 맞춰야 하는 영역

이 구조는 FollowYourCanvas 계열 아이디어를 Wan DiT 흐름에 맞게 유지한 형태라고 보면 된다.

---

## 3. sample builder 단계: 영상 한 덩어리를 어떻게 학습 문제로 바꾸는가

핵심 파일:

- `examples/wanvideo_outpaint/model_training/train_batch.py`
- `diffsynth/pipelines/wan_video_outpaint_sample_builder.py`

### 3.1 contiguous clip 추출

`train_batch.py`는 원본 영상에서 먼저 **연속된 프레임 묶음**을 뽑는다.  
이 경로에서는 “비디오 전체 의미를 길게 보는 것”보다 **학습용 clip 단위**가 먼저 중요하다.

즉, 학습 sample의 시작점은 보통 다음이다.

- video path
- prompt
- 시작 frame
- 고정 길이 clip

### 3.2 clip 안에서 anchor와 target을 만든다

`OutpaintSampleBuilder.build()`는 clip을 받아서 다음을 만든다.

- `target_video`
- `anchor_video`
- `condition_video`
- `condition_mask_video`
- `loss_mask_video`
- `relative_position`

여기서 직관은 단순하다.

- **anchor_video**: “이건 이미 알고 있다고 치자”
- **target_video**: “모델이 결국 맞춰야 할 정답”
- **condition_mask_video**: target 안에서 이미 known인 부분 표시
- **loss_mask_video**: 실제 loss를 줄 영역 표시
- `relative_position`: anchor가 target 기준 어디쯤 있는지 알려주는 기하 정보

### 3.3 왜 relative_position이 필요한가

`relative_position`은 대략 다음 의미를 담는다.

- anchor top - target top
- anchor left - target left
- anchor h / w
- target h / w

즉 layout token만 던져 주면 “무엇이 있는지”는 알 수 있어도,  
**그 layout이 현재 target 기준 어디에 있어야 하는지**는 따로 알려줘야 한다.

이 역할을 하는 것이 RRE(relative position encoding) 쪽이다.

---

## 4. pixel이 latent가 되고, latent가 token이 되는 과정

핵심 파일:

- `diffsynth/pipelines/wan_video_outpaint_condition_builder.py`
- `diffsynth/models/wan_video_vae.py`

이 단계에서 모델이 실제로 다루는 공간이 바뀐다.

- 처음에는 RGB video
- 그 다음은 **VAE latent**
- 그 다음은 **DiT query token**

### 4.1 먼저 VAE latent로 압축한다

`ConditionLatentBuilder.build()`는 target/condition 영상을 VAE로 encode한다.

즉 DiT는 raw pixel을 바로 보지 않고,  
**VAE latent 공간에서 diffusion을 수행**한다.

이때 직관적으로 보면:

- 시간 축도 줄고
- 공간 해상도도 줄어든다

예를 들어 81 frame clip이 있으면, Wan VAE 특성상 latent time 길이는 대략 21이 된다.

공간도 예를 들어 512x512 tile이면 latent에서는 64x64가 된다.

### 4.2 latent mask를 token mask로 바꾼다

Wan DiT 설정은 patch size가 `(1, 2, 2)`다.

즉 latent 공간에서

- 시간은 1칸 단위
- 공간은 2x2 latent patch 단위

로 토큰화된다.

그래서 `condition_mask_latents`는 그대로 끝나는 것이 아니라,  
다시 **token 단위 mask**인 `condition_mask_tokens`로도 변환된다.

이것이 중요한 이유는 DiT 안에서는 결국 “토큰 단위로”  
known/unknown을 판단해야 하기 때문이다.

### 4.3 token role: known / seam / unknown

이 구현의 핵심 중 하나가 `condition_token_roles`다.

각 query token은 다음 3개 역할 중 하나를 갖는다.

- **known**
- **seam**
- **unknown**

각각을 쉽게 말하면:

- known: 이미 condition으로 주어진 영역
- seam: known과 unknown의 경계 근처
- unknown: 모델이 적극적으로 채워야 하는 영역

이 분리는 나중에 LayoutAttn에서 매우 중요해진다.

왜냐하면 모델이 모든 토큰에 layout을 똑같이 강하게 주면,

- known 영역까지 흔들리거나
- seam 경계가 지저분해질 수 있기 때문이다.

그래서 토큰 역할을 미리 정해 두고,  
블록 안에서 **토큰별로 layout residual 세기를 다르게** 준다.

### 4.4 token timestep map

또 하나 중요한 것이 `token_timestep_map`이다.

이 값은 쉽게 말해:

- known token의 timestep은 0
- unknown token의 timestep은 현재 diffusion timestep

이 되도록 만든다.

이 말은 곧,

- known 토큰은 이미 정답처럼 취급하고
- unknown 토큰만 실제 denoising 대상처럼 취급

한다는 의미다.

즉 timestep embedding도 **토큰마다 다를 수 있다**.

---

## 5. “토큰은 누가 만들고, 무엇을 공유하나?”

이 부분이 가장 중요하다.

학습 경로에는 크게 3종류의 토큰/메모리가 있다.

### 5.1 query token

이것은 **현재 target latent**에서 만들어지는 토큰이다.

즉 DiT가 직접 업데이트하는 주인공은 query token이다.

이 token들은:

- self-attention에서 서로 보고
- layout-attention에서 anchor layout memory를 참고하고
- text-attention에서 prompt를 참고한다.

### 5.2 layout memory token

이것은 **anchor_video에서 뽑아낸 reference token**이다.

생성 흐름:

`anchor_video -> SAM encoder -> explicit layout extractor -> LayoutQFormer -> layout_tokens_pre_rre -> RRE fusion -> layout_memory_tokens`

중요한 점은 이 token들이 **현재 target의 query token과 다른 출처**라는 것이다.

- query token: target 쪽에서 생성
- layout memory token: anchor 쪽에서 생성

즉 query token이 “내가 지금 채워야 할 캔버스”라면,  
layout memory token은 “참고할 구조 메모”라고 보면 된다.

### 5.3 text context token

이것은 prompt encoder에서 나오는 텍스트 context다.

즉 각 DiT block은 대략 세 가지 정보를 본다.

1. 자기 자신(query token)
2. anchor에서 온 layout memory
3. prompt에서 온 text context

---

## 6. anchor에서 layout memory를 만드는 과정

핵심 파일:

- `diffsynth/models/wan_video_outpaint_layout_encoder.py`
- `diffsynth/models/wan_video_outpaint_rre.py`
- `diffsynth/pipelines/wan_video_outpaint.py`

### 6.1 SAMLayoutEncoder

`SAMLayoutEncoder`는 anchor 영상에서 layout 단서를 뽑아낸다.

크게 보면 내부는 다음 구성이다.

1. `FrozenSAMAnchorEncoder`
2. `ExplicitLayoutExtractor`
3. `LayoutQFormer`

직관적으로는:

- SAM 쪽이 anchor 영상의 강한 시각 특징을 뽑고
- extractor가 outpaint에 필요한 layout 성격을 더 정리하고
- QFormer가 이 많은 정보를 **DiT가 읽기 좋은 compact token set**으로 압축

한다고 보면 된다.

이 결과 중 핵심이 `layout_tokens_pre_rre`다.

코드 기준으로는 보통 **64개 layout token**이 만들어진다.

### 6.2 RRE: 위치 정보를 layout token에 합친다

anchor에서 얻은 layout token만으로는  
“그 구조가 현재 target에 대해 어디 방향으로 얼마나 떨어져 있는지”가 부족하다.

그래서 `relative_position`을 `RREEncoder`가 받아서  
`relative_position_emb`를 만든다.

그 다음 `RREFusion`이:

- `layout_tokens_pre_rre`
- `relative_position_emb`

를 합쳐서 `layout_memory_tokens`를 만든다.

즉 최종적으로 DiT가 보는 layout memory는

- anchor 시각 구조
- anchor와 target의 상대 위치

를 같이 품고 있는 memory라고 보면 된다.

---

## 7. 학습 시 DiT에 실제로 들어가는 입력은 무엇인가

핵심 파일:

- `diffsynth/pipelines/wan_video_outpaint.py`

학습에서 DiT 입력의 핵심은 `model_latents` 구성이다.

코드 흐름상 직관은 다음과 같다.

- known 영역: **condition latent를 그대로 사용**
- unknown 영역: **noisy target latent를 사용**

즉 전체 입력은 개념적으로 아래와 같다.

`model_latents = known clean condition + unknown noisy target`

이 조합이 중요한 이유는,

- known 영역은 이미 답을 알고 있으니 유지시키고
- unknown 영역만 diffusion으로 복원하게 만들기 때문이다.

즉 모델이 학습 중 보는 입력 자체가 이미  
“무엇은 고정, 무엇은 복원” 구조로 설계되어 있다.

---

## 8. latent가 DiT query token으로 바뀌는 과정

`model_fn_wan_video_outpaint()` 안에서 대략 다음 일이 일어난다.

1. timestep embedding 준비
2. text embedding 준비
3. latent patchify
4. patchified latent를 flatten해서 query token sequence 생성
5. rotary positional encoding 준비
6. 모든 DiT block을 순서대로 통과

### 8.1 patchify 이후 query token 개수 예시

Wan2.1 T2V 1.3B 기준:

- patch size: `(1, 2, 2)`
- DiT layer 수: 30
- hidden dim: 1536

예를 들어 81-frame / 512x512 tile이면:

- VAE latent time ≈ 21
- latent spatial = 64 x 64
- patchify 후 spatial token grid = 32 x 32

즉 query token 수는 대략:

`21 x 32 x 32 = 21,504`

개라고 보면 된다.

이 21,504개 token이 **현재 tile/clip의 내부 상태**를 나타내는 주 token들이다.

---

## 9. DiT block 하나 안에서 실제로 일어나는 순서

핵심 파일:

- `diffsynth/models/wan_video_dit.py`
- `diffsynth/models/wan_video_outpaint_attention.py`

현재 outpaint 경로에서 block 순서는 다음이다.

`Self-Attn -> LayoutAttn -> Text-Attn -> FFN`

이 순서를 쉬운 말로 풀면:

1. **Self-Attn**  
   현재 query token들끼리 먼저 서로 정보를 본다.
2. **LayoutAttn**  
   그다음 anchor에서 온 layout memory를 참고한다.
3. **Text-Attn**  
   그다음 prompt text를 참고한다.
4. **FFN**  
   마지막으로 채널 방향 비선형 변환을 한다.

이 순서가 중요한 이유는,  
현재 구현이 layout을 self-attention과 text-attention 사이에 끼워 넣었기 때문이다.

즉 블록마다 흐름은 대충 이렇게 이해하면 된다.

- 먼저 “내 내부 상태를 정리”하고
- 그다음 “anchor 구조를 참고”하고
- 그다음 “텍스트 조건을 참고”한다.

---

## 10. LayoutAttn 안에서 토큰이 어떻게 공유되는가

이 문서의 핵심 설명 파트다.

### 10.1 query는 현재 target token이다

LayoutAttn의 query는 현재 block의 `x`, 즉 **현재 target query token들**이다.

즉 layout attention은 “anchor token끼리 상호작용”하는 모듈이 아니라,

- 현재 target query가
- anchor-derived memory를 참조하는

**cross-attention 성격의 구조**라고 이해하면 쉽다.

### 10.2 fine memory / coarse memory

현재 구현은 layout memory를 두 스케일로 본다.

- fine 쪽
- coarse 쪽

코드 기준으로는:

- fine memory는 우선 `layout_memory_tokens`
- coarse memory는 `layout_spatial_coarse_tokens`

를 사용한다.

즉 query token은 layout memory를 한 가지 방식으로만 보지 않고,

- 조금 더 직접적인 compact memory
- 좀 더 거친 spatial memory

를 함께 참고한다.

### 10.3 geometry modulation

`relative_position_emb`는 attention 전에 Q/K에 modulation으로 들어간다.

쉽게 말하면:

- 그냥 “무엇이 있는가”만 보는 게 아니라
- “현재 target 기준으로 어느 방향의 layout인가”를 반영해서
- attention 방향을 살짝 기울여 준다.

즉 같은 anchor token이라도  
현재 target의 상대 위치가 다르면 참고 방식이 달라질 수 있다.

### 10.4 role gate: known / seam / unknown별 가중치

가장 중요한 제어는 여기다.

현재 구현은 역할별로 layout residual 세기를 다르게 둔다.

직관적으로:

- known token: 거의 0에 가깝게 억제
- seam token: 중간 정도
- unknown token: 가장 강하게 반영

왜 이렇게 하냐면:

- known은 이미 condition이 있으므로 layout으로 흔들 필요가 적고
- unknown은 새로 채워야 하므로 anchor layout을 가장 많이 참고해야 하며
- seam은 그 중간에서 경계 정리를 돕기 때문이다.

즉 layout information은 **모든 토큰에 균일하게 뿌려지는 것이 아니라**,  
토큰 역할에 따라 선택적으로 세기가 달라진다.

### 10.5 같은 layout payload가 모든 블록에 반복 전달된다

현재 `model_fn_wan_video_outpaint()`는  
한 번 만든 `layout_dit_input`을 **모든 DiT block에 그대로 전달**한다.

이 말은 곧:

- block 1만 anchor를 참고하는 것이 아니라
- block 2, 3, ..., 30도 같은 layout source를 계속 본다

는 뜻이다.

즉 “layout을 초반에 한 번만 섞고 끝”이 아니라,
**전 블록에 걸쳐 반복적으로 참고시키는 구조**다.

이 점이 실제 token 공유 관점에서 매우 중요하다.

정리하면 학습 중 공유 구조는 아래와 같다.

- **같은 query token sequence**가 block을 거치며 점진적으로 업데이트됨
- **같은 layout payload**가 모든 block에 재사용됨
- **같은 text context**도 모든 block에서 재사용됨
- 하지만 **token 역할(known/seam/unknown)**에 따라 layout 반영 강도는 토큰별로 다름

---

## 11. Self-Attn과 LayoutAttn의 차이를 감각적으로 이해하기

### Self-Attn

Self-Attn은 현재 target token들끼리 서로 이야기한다.

즉

- 왼쪽 위 token
- 가운데 token
- 아래쪽 token

이 모두 **현재 clip/tile 내부 문맥**을 교환한다.

이 단계는 “현재 내가 가진 noisy/known 혼합 상태를 내부적으로 정리하는 단계”라고 보면 된다.

### LayoutAttn

LayoutAttn은 그 다음 단계에서

- 현재 target token들이
- anchor에서 뽑은 layout memory를 참고

하게 만든다.

즉 Self-Attn이 **내부 회의**라면,  
LayoutAttn은 **reference sheet를 옆에 펴 놓고 다시 보는 단계**다.

---

## 12. timestep 하나의 실제 흐름을 아주 단순화해서 보면

학습 시 timestep 하나에서 일어나는 일은 대략 아래와 같다.

1. target latent에 noise를 섞는다.
2. known 영역은 clean condition latent로 유지한다.
3. unknown 영역만 noisy target을 쓴다.
4. anchor에서 layout memory를 만든다.
5. target 쪽 latent를 query token으로 바꾼다.
6. 각 block에서  
   `Self-Attn -> LayoutAttn -> Text-Attn -> FFN`  
   순서로 업데이트한다.
7. 예측 결과와 scheduler target을 비교한다.
8. unknown 영역 중심으로 loss를 계산한다.

즉 전체 학습의 목적은  
“anchor와 text를 참고해서 unknown 영역을 점점 잘 복원하는 방향으로 query token을 학습”시키는 것이다.

---

## 13. loss는 왜 unknown 중심인가

핵심 파일:

- `diffsynth/pipelines/wan_video_outpaint.py`
  - `FlowMatchOutpaintLoss`

loss는 기본적으로 **unknown 영역에 집중**한다.

이것은 구조적으로 자연스럽다.

왜냐하면:

- known 영역은 이미 답을 condition으로 받았고
- 우리가 정말 맞추고 싶은 것은 unknown outpaint 영역이기 때문이다.

즉 이 학습은 “전체 비디오 복원”이라기보다,

**known을 기준점으로 두고 unknown을 채우는 법**을 배우는 학습이다.

---

## 14. 이 구조를 한 문장씩 다시 요약하면

### 14.1 샘플 관점

- 비디오 clip 하나를 그냥 통째로 학습하지 않는다.
- anchor/target 관계를 가진 outpaint sample로 바꾼다.

### 14.2 token 관점

- target는 query token이 된다.
- anchor는 layout memory token이 된다.
- prompt는 text context token이 된다.

### 14.3 공유 관점

- query token들은 self-attention에서 서로 공유한다.
- 모든 query token은 같은 layout memory bank를 참고한다.
- 같은 layout payload가 30개 block 전체에 반복 사용된다.
- 하지만 known/seam/unknown 역할에 따라 layout 반영 강도는 다르게 조절된다.

### 14.4 학습 목적 관점

- known은 지키고
- unknown은 채우고
- seam은 자연스럽게 연결되도록

학습하는 구조다.

---

## 15. 코드를 읽을 때 따라가면 좋은 함수 순서

학습 흐름을 실제 코드로 다시 따라가고 싶다면 아래 순서가 가장 보기 쉽다.

1. `examples/wanvideo_outpaint/model_training/train.py`
2. `examples/wanvideo_outpaint/model_training/train_runtime.py`
3. `examples/wanvideo_outpaint/model_training/train_batch.py`
4. `diffsynth/pipelines/wan_video_outpaint_sample_builder.py`
5. `diffsynth/pipelines/wan_video_outpaint_condition_builder.py`
6. `diffsynth/pipelines/wan_video_outpaint.py`
   - `build_layout_dit_input`
   - `build_layout_conditioning_payload`
   - `model_fn_wan_video_outpaint`
   - `FlowMatchOutpaintLoss`
7. `diffsynth/models/wan_video_dit.py`
8. `diffsynth/models/wan_video_outpaint_attention.py`

---

## 16. 최종 핵심 요약

이 repo의 Wan Video Outpaint 학습은 단순히
“영상 -> DiT -> loss”가 아니다.

실제로는:

1. **anchor/target 관계를 가진 sample을 만들고**
2. **known/seam/unknown 역할을 token 단위로 정리하고**
3. **anchor에서 layout memory를 뽑아**
4. **모든 DiT block에서 반복 참고시키며**
5. **unknown 영역을 중심으로 복원 학습**

하는 구조다.

토큰 공유 관점에서 가장 중요한 한 문장만 남기면 이렇다.

> 현재 target query token들은 서로 self-attention으로 정보를 주고받고, 동시에 anchor에서 추출한 같은 layout memory를 모든 block에서 반복 참조하지만, 각 토큰이 known / seam / unknown 중 무엇인지에 따라 그 layout의 반영 세기는 다르게 제어된다.
