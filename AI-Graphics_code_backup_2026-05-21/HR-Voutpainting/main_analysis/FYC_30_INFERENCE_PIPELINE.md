# FYC 추론 단계 분석

## 1. 이 문서가 답하는 질문

> **FYC의 추론은 어떤 입력을 받아 어떤 단계로 진행되며, outpainting 결과는 어떤 절차를 거쳐 생성되는가?**

짧은 결론:

- 추론은 학습과 달리 “큰 canvas 전체를 한 번에 생성”하지 않는다.
- 대신
  - **round-wise canvas growth**
  - **temporal chunking**
  - **spatial multi-diffusion tiling**
  - **Gaussian overlap blending**
를 조합해 점진적으로 확장한다.

---

## 2. 엔트리 포인트

## 2.1 promptless script

- 파일: `FYC/inference_outpainting-dir.py`
- 역할:
  - 비디오 입력
  - 중간 프레임 기반 Qwen prompt 생성
  - `AnimationPipeline` 호출

핵심 라인:
- prompt 생성 함수: `FYC/inference_outpainting-dir.py:76-88`
- 실제 prompt 생성 호출: `FYC/inference_outpainting-dir.py:261-262`

## 2.2 prompt-given script

- 파일: `FYC/inference_outpainting-dir-with-prompt.py`
- 역할:
  - config의 `prompts_input`, `negative_prompt_input` 사용
  - 같은 pipeline 호출

핵심 라인:
- `FYC/inference_outpainting-dir-with-prompt.py:257-260`

---

## 3. 현재 공개 inference script의 입력 가정

중요한 사실:

현재 공개 script는 범용 긴 비디오 전체를 다루는 완성형 script라기보다,
**64-frame demo/eval driver**에 가깝다.

### 실제 동작

1. `video_dir`에서 mp4를 읽음
2. **항상 첫 64프레임만 사용**
3. `fps=8`로 고정
4. normalize만 수행

근거:
- `FYC/inference_outpainting-dir.py:237-242,256`
- `FYC/inference_outpainting-dir-with-prompt.py:238-242,256`

즉 training처럼 dynamic stride / random time crop은 inference script에서 하지 않는다.

---

## 4. 목표 canvas를 어떻게 정하나

각 inference config는:

- 내부 target tile/window: `anchor_target_sampling.target_size = [512, 512]`
- 최종 outpaint target canvas: `target_size`
- 최소 overlap: `min_overlap`

예:
- `FYC/infer-configs/infer-9-16.yaml:47-77`

### `get_canvas_size(...)`

정의:
- `FYC/inference_outpainting-dir.py:53-73`

역할:

1. 현재 입력 크기와 목표 크기를 비교
2. 한 번에 갈 수 있으면 single round
3. 너무 크면 intermediate canvas size 리스트 생성

즉 추론은:

```text
input canvas
-> mid canvas 1
-> mid canvas 2
-> final target canvas
```

처럼 여러 round로 갈 수 있다.

---

## 5. 외부 script에서 round loop가 어떻게 도는가

inference script는 각 비디오마다:

1. 입력 clip 준비
2. prompt 준비
3. `canvas_sizes = get_canvas_size(...)`
4. `for outpainting_round in range(len(canvas_sizes))`
5. 현재 round의 canvas size로 pipeline 호출
6. 출력 결과를 다음 round 입력으로 업데이트

근거:
- `FYC/inference_outpainting-dir.py:248-291`
- `FYC/inference_outpainting-dir-with-prompt.py:247-290`

즉 **한 round의 출력이 다음 round의 입력**이 된다.

---

## 6. `AnimationPipeline.__call__` 전체 흐름

정의:
- `FYC/animatediff/pipelines/pipeline_animation_inference.py:429-733`

아래는 핵심 단계별 정리다.

---

## 6.1 prompt encoding

pipeline은 먼저 text prompt를 CLIP text embedding으로 바꾼다.

근거:
- `FYC/animatediff/pipelines/pipeline_animation_inference.py:174-261`

지원 항목:
- positive prompt
- negative prompt
- classifier-free guidance용 uncond text

---

## 6.2 temporal chunking 준비

pipeline은 일반적으로:

- `t_length = 64`
- `t_overlap = 16`

을 쓴다.

근거:
- `FYC/animatediff/pipelines/pipeline_animation_inference.py:458-460`

그리고 video length에 따라 temporal sliding window를 만든다.

근거:
- `FYC/animatediff/pipelines/pipeline_animation_inference.py:488-511`

하지만 현재 공개 inference script는 처음부터 64프레임만 넘기므로,
**실제로는 temporal chunk 하나만 쓰는 경우가 대부분**이다.

---

## 6.3 큰 canvas 안에 source video를 중앙 배치

이 단계가 학습과 가장 다르다.

학습은 큰 clip 내부에서 target window를 뽑지만,
추론은 **source video를 더 큰 target canvas 중앙에 넣고 주변을 생성**한다.

### 관련 함수

- pixel pad 계산: `get_pixel_pad(...)`
  - `FYC/animatediff/pipelines/pipeline_animation_inference.py:393-399`
- pipeline 내부 배치:
  - `FYC/animatediff/pipelines/pipeline_animation_inference.py:551-560`

### 실제 절차

1. 목표 `height, width` canvas를 만든다
2. 원본 비디오를 그 중앙에 삽입
3. padding 정보(`pixel_pad`)를 저장
4. 원본이 놓인 중앙 영역을 `anchor_pixels_values`로 간주

즉 추론에서 anchor는:

> **현재 round canvas 안에 배치된 known source video 영역**

이다.

---

## 6.4 known/unknown mask 생성

source 영역을 중앙에 배치한 뒤 `video_mask(videos, pixel_pad=...)`를 호출한다.

근거:
- `FYC/animatediff/pipelines/pipeline_animation_inference.py:559-583`
- `FYC/animatediff/utils/video_mask.py:20-38`

의미:
- 중앙 known 영역은 `mask=0`
- 바깥 outpainting 영역은 `mask=1`

이 mask는 이후 latent resolution으로 resize된다.

---

## 6.5 masked source latent 준비

pipeline은 padded canvas video를 VAE encode해서 `latents_image_masked`를 만든다.

근거:
- `FYC/animatediff/pipelines/pipeline_animation_inference.py:565-582`

이 값은 conceptually:

> “known source를 포함한 reference latent”

역할을 한다.

---

## 6.6 anchor layout feature 추출

추론도 학습과 같은 LE 경로를 쓴다.

1. `anchor_pixels_values`를 temporal chunk 단위로 자름
2. `_encode_image_prompt_plus(...)` 호출
3. CLIP 또는 SAM feature 추출
4. 이후 UNet 안에서 token bank로 변환됨

근거:
- `_encode_image_prompt_plus`: `FYC/animatediff/pipelines/pipeline_animation_inference.py:347-390`
- chunk loop: `FYC/animatediff/pipelines/pipeline_animation_inference.py:585-599`

즉 추론도 anchor를 단순 pixel condition으로 쓰지 않고,
**layout/reference token source**로 쓴다.

---

## 6.7 초기 노이즈 latent 준비

target canvas 크기에 맞는 초기 random latent를 만든다.

근거:
- `FYC/animatediff/pipelines/pipeline_animation_inference.py:517-549`

이 latent가 diffusion denoising의 출발점이다.

---

## 6.8 denoising loop의 입력 구성

각 timestep, 각 temporal chunk에서 pipeline은 아래 입력을 조립한다.

```text
latents_outpaint =
  [current noisy latent,
   mask latent,
   masked source latent]
```

근거:
- `FYC/animatediff/pipelines/pipeline_animation_inference.py:626-631`

즉 추론도 학습과 동일하게 **9채널 outpainting 입력 구조**를 유지한다.

---

## 6.9 classifier-free guidance 구성

pipeline은 두 가지 guidance 개념을 분리해 갖고 있다.

1. **text guidance**
2. **adapter/layout guidance**

판정:
- `guidance_scale_text > 1.0`
- `guidance_scale_adapter > 1.0`

근거:
- `FYC/animatediff/pipelines/pipeline_animation_inference.py:477-478`

공개 config는 대부분:
- `guidance_scale_text: 8.`
- `guidance_scale_adapter: -1`

근거:
- 예: `FYC/infer-configs/infer-9-16.yaml:52-56`

즉 기본 설정에서는:
- text CFG는 켜짐
- adapter를 따로 증폭하는 CFG는 꺼짐

---

## 6.10 single-window path vs multi-diffuse path

### A. single-window path

canvas가 작으면 한 번에 UNet을 태운다.

이때 relative position은 고정값:

```text
[0, 0, original_h, original_w, 512, 512]
```

근거:
- `FYC/animatediff/pipelines/pipeline_animation_inference.py:665-678`

### B. multi-diffuse path

canvas가 크면 `multi_diffuse(...)`를 사용한다.

호출:
- `FYC/animatediff/pipelines/pipeline_animation_inference.py:653-663`

즉 큰 canvas를 **512×512 spatial tile** 단위로 나눠서 풀어낸다.

---

## 7. `multi_diffuse(...)` 내부 구조

정의:
- `FYC/animatediff/pipelines/pipeline_animation_inference.py:735-849`

## 7.1 tile grid 생성

latent 공간에서:

- tile width / height
- overlap width / height

를 기준으로 grid를 만든다.

근거:
- `FYC/animatediff/pipelines/pipeline_animation_inference.py:741-780`

## 7.2 각 tile의 relative position 계산

각 tile마다:

```text
[
  input_start_y - anchor_start_y,
  input_start_x - anchor_start_x,
  original_h,
  original_w,
  tile_h,
  tile_w
]
```

를 계산한다.

근거:
- `FYC/animatediff/pipelines/pipeline_animation_inference.py:787-799`

이게 tile-level RRE다.

## 7.3 tile별 UNet 예측

각 tile는:
- 자기 tile latent
- 같은 위치의 mask latent
- 같은 위치의 source latent

를 입력으로 쓰고,
text + layout token + fps + relative position 조건으로 UNet을 돌린다.

근거:
- `FYC/animatediff/pipelines/pipeline_animation_inference.py:788-811`

## 7.4 Gaussian overlap blending

tile 결과를 그냥 붙이지 않고,
2D Gaussian weight로 weighted sum 후 normalize한다.

근거:
- weight 생성: `FYC/animatediff/pipelines/pipeline_animation_inference.py:752-753,852-867`
- 합치기: `FYC/animatediff/pipelines/pipeline_animation_inference.py:817-847`

즉 spatial stitching은 hard paste가 아니라 **soft blending**이다.

---

## 8. temporal overlap blending

temporal chunk도 겹치게 잘라서 denoise하고, 다시 Gaussian weight로 합친다.

근거:
- temporal weights: `FYC/animatediff/pipelines/pipeline_animation_inference.py:402-412,602-604`
- accumulation: `FYC/animatediff/pipelines/pipeline_animation_inference.py:610-611,693-695`

즉 FYC 추론은

- **space에서도 overlap blending**
- **time에서도 overlap blending**

을 한다.

---

## 9. decode와 최종 후처리

## 9.1 latent decode

최종 latent는 VAE decode된다.

근거:
- `FYC/animatediff/pipelines/pipeline_animation_inference.py:263-275,705-718`

## 9.2 replace / smooth

출력 후:

- `get_boundingbox(...)`로 visualization box 생성
- `replace_video(...)`로 known/generated 경계 부근을 smooth blending

근거:
- pipeline call tail: `FYC/animatediff/pipelines/pipeline_animation_inference.py:723-730`
- util 구현:
  - `FYC/animatediff/utils/util.py:75-111`
  - `FYC/animatediff/utils/util.py:114-120`

즉 최종 저장물은 단일 video만이 아니라:

- raw generated
- overlap visualization
- replace version
- smoothed version

등이 될 수 있다.

---

## 10. 학습과 추론의 핵심 차이

| 항목 | 학습 | 추론 |
| --- | --- | --- |
| 시간 샘플링 | random stride + random 64-frame crop | 현재 script는 first 64 frames 고정 |
| 공간 입력 | 1440×2560 전처리 후 내부 target 512×512 샘플링 | 원본 video를 더 큰 canvas 중앙에 배치 |
| target 정의 | clip 내부 random target window | outpaint target canvas 전체 |
| 공간 처리 방식 | single target window | tile-wise multi-diffuse 가능 |
| 결과 사용 | loss 계산 | round-wise canvas growth + decoded video 저장 |

---

## 11. 추론 파이프라인의 본질

FYC 추론의 가장 중요한 구조는 다음 한 문장으로 정리할 수 있다.

> **“고정된 known source(anchor)를 기준으로, 상대 위치가 다른 target tiles를 순차적으로 생성하고, 그 결과를 시간/공간 overlap blending으로 합성해 더 큰 video canvas를 만든다.”**

즉 FYC는 “거대한 frame을 한 번에 직접 생성하는 모델”이 아니라,
**anchor-conditioned local outpainting operator를 반복적으로 적용하는 시스템**이다.

이 관점이 나중에 Wan DiT로 옮길 때도 가장 중요하다.
