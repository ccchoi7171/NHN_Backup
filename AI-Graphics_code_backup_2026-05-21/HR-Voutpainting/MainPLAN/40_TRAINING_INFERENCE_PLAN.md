# Training and Inference Plan

## 1. 목적

이 문서는 실제 학습 루프와 추론 루프를 **어떤 순서로 실행해야 하는지**를 코드 구현 관점에서 고정한다.

핵심 목표는 3개다.

1. training path와 inference path가 같은 condition contract를 쓰게 만들 것
2. 데이터 흐름과 좌표계를 사람/에이전트가 모두 추적 가능하게 만들 것
3. FYC를 참고하되 Wan/DiT에 맞게 바뀌는 지점을 명확히 드러낼 것

---

## 2. Training path — 실제 데이터 흐름

## 2.1 High-level flow

```text
CSV row (video_path/caption or video/prompt)
↓
alias normalize -> canonical {video, prompt}
↓
random 81-frame clip load (no center crop)
↓
OutpaintSampleBuilder
  - target_video
  - anchor_video
  - condition_video
  - condition_mask_video
  - loss_mask_video
  - relative_position
↓
ConditionLatentBuilder
  - input_latents (= target_latents)
  - condition_latents
  - condition_mask_latents
  - unknown_mask_latents
  - condition_mask_tokens
↓
LayoutEncoderV1(anchor_video) -> layout_tokens
↓
RREEncoder(relative_position) -> relative_position_emb
↓
layout_dit_input 조립
↓
FlowMatchOutpaintLoss
  - timestep sample
  - noisy target 생성
  - model_latents 조립
  - token_timestep_map 생성
  - model_fn_wan_video_outpaint 호출
  - unknown-region masked loss
```

---

## 2.2 stock diffsynth 경로와의 차이

stock `examples/wanvideo/model_training/train.py` 는 대략:
- dataset -> `data["video"]`
- `get_pipeline_inputs()` -> `input_video`
- `InputVideoEmbedder` -> `input_latents`
- `FlowMatchSFTLoss`

로 간다.

### stock Wan2.1-T2V baseline input schema
- positive input: `prompt`
- shared video input: `input_video`
- geometry input: `height`, `width`, `num_frames`
- scheduler/runtime input: `cfg_scale`, `tiled`, `cfg_merge`, `rand_device`

즉 stock baseline은 **prompt + input_video** 만으로 T2V를 푼다.

### outpaint v1이 추가하는 입력 요소
- raw clip 단계: `target_video`, `anchor_video`, `condition_video`, `condition_mask_video`, `loss_mask_video`, `relative_position`, `sample_meta`
- latent/layout 단계: `condition_latents`, `condition_mask_latents`, `unknown_mask_latents`, `layout_tokens`, `relative_position_emb`, `condition_mask_tokens`, `token_timestep_map`

outpaint v1은 여기서 두 가지가 달라진다.

1. `data["video"]` 는 **raw clip** 이지 곧장 model target이 아니다.
2. `FlowMatchSFTLoss` 대신 **custom sample/condition/layout/timestep map** 을 포함한 `FlowMatchOutpaintLoss` 가 필요하다.

즉 training entry도 outpaint 전용으로 분리하는 것이 맞다.

---

## 2.3 학습 입력이 최종적으로 무엇이 되는가

실제 DiT denoiser 입장에서 학습 입력은 아래다.

### latent input
- `model_latents: [B, 16, 21, 64, 64]`

### context input
- `prompt context: [B, N_text, 4096] -> text_embedding -> [B, N_text, 1536]`

### layout input
- `layout_dit_input`
  - `layout_tokens: [B, 64, 1536]`
  - `relative_position_emb: [B, 1, 1536]`
  - `condition_mask_tokens: [B, 21504]`

### timestep input
- scalar scheduler timestep `t`
- token-wise expanded `token_timestep_map: [B, 21504]`

즉 v1 model은 사실상 아래 네 가지 조건으로 동작한다.

```text
(prompt, model_latents, layout_tokens, token_timestep_map)
```

---

## 2.4 학습 시 실제 예측 대상

예측 대상은 `target_latents` 전체가 아니라,
**unknown region에서의 FlowMatch training target** 이다.

### 이유
known region은 이미 `condition_latents` 로 주입돼 있고,
outpainting의 본질은 unknown 영역을 복원하는 것이다.

### 최종 규칙
- known region: input conditioning 역할
- unknown region: prediction / loss 역할

즉 loss는 다음 개념을 따른다.

```python
training_target = scheduler.training_target(target_latents, noise, t)
loss = mse(noise_pred, training_target) on unknown_mask_latents only
```

---

## 2.5 training에서 꼭 저장해야 하는 debug artifact

각 batch 또는 validation sample마다 최소 아래를 저장할 수 있어야 한다.

1. `target_video`
2. `anchor_video`
3. `condition_video`
4. `condition_mask_video`
5. `relative_position`
6. `sample_meta`
7. optional `condition_mask_tokens` shape/stat dump

이게 없으면 geometry bug와 mask bug를 잡기 어렵다.

---

## 2.6 trainable schedule

### Phase A — 새 경로만 안정화
학습 대상:
- `LayoutEncoderV1`
- `RREEncoder`
- `ParallelLayoutAttention`
- block별 `layout_alpha`

동결:
- base Wan DiT
- text encoder
- VAE

### Phase B — 삽입 block 약한 적응
추가 학습 대상:
- 삽입 block의 `q/k/v/o`
- 또는 삽입 block 전체

### Phase C — optional broader finetune
조건:
- A/B 에서 병목이 명확할 때만

원칙:
- v1 완료 기준은 A/B 로 잡는다.

---

## 3. Inference path — 실제 실행 흐름

## 3.1 v1 inference의 입력 계약

입력은 기본적으로 아래를 가진다.

- input source video
- target output size
- prompt / negative prompt
- round / tile config

### v1 공식 범위
- square tile/window 기반 outpainting 중심
- clip-level 81 frame 중심
- tile size = **512×512**
- final output canvas aspect는 round scheduler가 정하며, 각 tile/window 자체는 square로 유지한다.
- spatial coordinates = 16px grid

---

## 3.2 입력 video는 어떻게 resize / crop / pad 되는가

이 부분은 반드시 명확해야 한다.

### 원칙 1 — input content를 함부로 crop 하지 않는다
v1 기본은 **fit-inside resize + pad** 다.

즉:
- 입력이 정사각형이 아니어도 내용을 버리지 않고
- target round canvas 안에 aspect-preserving resize로 넣고
- 남는 부분은 pad 처리한다.

### 원칙 2 — quantize to 32
resize 후 source canvas size와 padding 좌표는 모두 **16 pixel grid** 로 맞춘다.

### 원칙 3 — round 0 anchor는 input source 전체
round 0 에서 anchor는 tile overlap의 일부가 아니라,
**입력 source video 전체가 들어간 known source canvas** 다.

---

## 3.3 round-wise canvas growth

FYC의 round 개념은 유지한다.

### 규칙
- 한 번에 최종 거대 canvas를 직접 생성하지 않는다.
- `input canvas -> mid canvas -> final canvas` 식으로 간다.
- round의 출력은 다음 round의 anchor/source canvas 가 된다.

### round size 생성 원칙
FYC의 `get_canvas_size(...)` 아이디어를 유지하되,
v1에서는 각 round size를 **16px grid** 로 quantize 한다.

### anchor 정의
- round 0: anchor = resized input source canvas
- round n>0: anchor = previous round output canvas

즉 한 round 안에서는 anchor가 고정이다.

---

## 3.4 한 round 안에서 무엇이 tile마다 달라지는가

anchor는 round마다 1개다.
따라서 한 round 안에서 LE도 **1번만** 수행한다.

### round 시작 시 1회 수행
- `anchor_video` 준비
- `LayoutEncoderV1(anchor_video) -> layout_tokens`

### tile마다 달라지는 것
- `target_window` 좌표
- `condition_video_tile`
- `condition_mask_tile`
- `relative_position_tile`

즉 tile별 차이는 **geometry + sparse known overlap** 이고,
layout token bank 자체는 round 내 재사용한다.

---

## 3.5 tile window 정의

v1에서 tile은 항상 **model target size와 동일한 window** 다.

- `tile_height = 512`
- `tile_width = 512`

### tile 생성 규칙
- round canvas를 overlapping tiles로 분할
- tile stride는 tile size보다 작다
- overlap 폭도 16px grid에 정렬한다
- known overlap이 전혀 없는 tile은 처리하지 않는다

### 중요
training에서도 target window는 512×512 이므로,
inference tile contract와 training target contract가 맞는다.

---

## 3.6 tile별 `condition_video` / `condition_mask` 생성

각 tile에서:
1. round anchor(canvas)와 현재 tile의 intersection을 구한다.
2. tile-local canvas를 만든다.
3. intersection 부분은 known pixel로 채우고 나머지는 0으로 둔다.
4. 같은 위치에 `condition_mask_tile = 1`

즉 inference의 tile별 condition은 training의 `condition_video` 와 정확히 같은 의미다.

---

## 3.7 tile별 `relative_position` 생성

anchor는 round 전체 known canvas이므로,
각 tile은 round anchor에 대한 상대 geometry를 가져야 한다.

### v1 규칙
`relative_position` 은 항상 tile-local target 기준으로 정의한다.

즉 각 tile에 대해:

```text
[dy, dx, anchor_h, anchor_w, tile_h, tile_w]
```

- `anchor_h, anchor_w` = current round anchor(canvas) size
- `tile_h, tile_w` = 512, 512
- `dy, dx` = tile center 와 anchor center 의 상대 위치

### 결과
- training에서 anchor가 target보다 큰 경우를 포함해야 하는 이유가 여기서 생긴다.
- round n>0 에서는 실제로 anchor가 tile보다 클 수 있다.

---

## 3.8 denoise loop inside each round

round 단위의 global latent canvas를 잡고 denoise 한다.

### 개념 flow

```text
round anchor -> layout_tokens 1회 생성
↓
global round latents initialize
↓
for each timestep t:
    for each tile:
        extract tile latents
        build condition_latents_tile / mask_tile / relative_position_tile
        compose model_latents_tile
        run model_fn_wan_video_outpaint
        get tile prediction
    merge tile predictions on full round canvas
    global scheduler step
    known-region reclamp
↓
round output decode or carry to next round
```

---

## 3.9 step-level merge 원칙 (FYC와의 차이 포함)

FYC의 핵심 아이디어는 tile overlap을 Gaussian으로 섞는 것이다.
이 아이디어는 유지한다.

하지만 v1 Wan 구현에서는 merge 위치를 바꾼다.

### FYC current code 쪽에 더 가까운 방식
- tile별 `scheduler.step` 결과(latents)를 먼저 구한 뒤
- tile outputs 를 blend

### v1 Wan에서 확정하는 방식
1. 현재 timestep에서 각 tile latent를 준비
2. 각 tile별 `model prediction` (`noise_pred` 또는 velocity pred) 계산
3. tile prediction을 full-canvas accumulator에 scatter
4. overlap 구간은 Gaussian weight map으로 가중합
5. weight sum으로 normalize
6. **합쳐진 full-canvas prediction으로 단 한 번 global scheduler step 수행**
7. known region reclamp

즉 merge 위치는:
- `after per-tile scheduler.step` 가 아니라
- **`before global scheduler.step`** 이다.

### 왜 바꾸는가
1. global scheduler state를 한 번만 관리할 수 있다.
2. known-region reclamp를 round canvas 차원에서 일관되게 적용할 수 있다.
3. token-wise timestep/mask contract가 tile 간에 덜 꼬인다.

---

## 3.10 Gaussian overlap weighting

### keep from FYC
- overlap 영역을 uniform average 하지 않고 Gaussian weight 로 가중합
- temporal chunking이 들어가면 temporal Gaussian도 사용할 수 있음

### v1 scope
- 우선 spatial Gaussian overlap weighting만 필수
- temporal chunking은 clip-level 81f 기준에서는 optional

### 구현 원칙
- weight map shape 는 tile latent spatial size 와 일치해야 한다.
- contributors / weight sum normalization 을 반드시 수행한다.
- overlap이 없는 영역은 weight 1 처럼 동작해야 한다.

---

## 3.11 known-region reclamp

학습과 동일하게 inference에서도:

```python
latents = condition_mask_latents * condition_latents + unknown_mask_latents * latents
```

를 denoising 초기뿐 아니라 **매 global scheduler step 이후에도** 반복한다.

### 이유
known region drift를 막지 못하면 outpainting 결과가 source와 벌어지기 쉽다.

---

## 3.12 round 종료 후 output video는 어떻게 만들어지는가

1. 마지막 timestep까지 round latent canvas를 업데이트
2. round latent canvas를 VAE decode
3. 이 decoded video가 current round output
4. next round 가 있으면 이를 다시 anchor/source canvas 로 사용
5. 최종 round output을 user-facing output video 로 저장

즉 최종 output video는:
- tile outputs 를 마지막에 붙인 결과가 아니라
- **global round latents 를 step-by-step 합성해 얻은 최종 canvas** 를 decode 한 것이다.

---

## 4. FYC에서 무엇을 그대로 참고하고, 무엇을 바꾸는가

## 그대로 참고할 것
1. anchor-target problem setup
2. RRE 6D geometry
3. round-wise canvas growth
4. overlap-aware Gaussian tile blending
5. 한 round 안 anchor 재사용

## Wan/DiT에 맞게 바꿀 것
1. U-Net 9-channel concat → latent composition + LayoutAttn
2. SAM LE → Wan latent-based LE
3. tile post-step latent merge → **per-step prediction merge + global scheduler step**
4. FYC CLIP/IP adapter branch → DiT self-attn parallel branch
5. DDIM/DDPM style pixel-vae path → Wan FlowMatch latent-video path

---

## 5. 학습/추론 공통 invariants

1. same `relative_position` contract
2. same `condition_mask` semantics (`known=1`)
3. same `unknown_mask = 1 - condition_mask`
4. same LayoutEncoder input type (`anchor_video`)
5. same LayoutAttn insertion blocks
6. same latent reclamp rule
7. same token-wise timestep-map rule
8. same 16px spatial grid alignment rule

이 8개 중 하나라도 달라지면 디버깅 난이도가 급격히 올라간다.

---

## 6. 이 문서의 핵심 결론

1. training은 raw clip을 바로 Wan에 넣는 게 아니라, `OutpaintSampleBuilder`를 거쳐 target/anchor/condition/geometry로 다시 정의한다.
2. inference는 round anchor를 기준으로 layout tokens를 한 번 만들고, tile마다 sparse condition과 relative_position만 바꾼다.
3. FYC의 tiled Gaussian 철학은 유지하지만, v1 Wan 구현에서는 **prediction merge → global scheduler step** 순서로 재설계한다.
4. known region reclamp는 학습과 추론 모두에서 핵심 invariant 다.
