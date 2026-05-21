# Data and Task Plan

## 1. 목적

이 문서는 OpenVid 계열 비디오와 캡션을 **Wan outpainting 학습 sample**로 바꾸는 규격을 고정한다.

핵심 문장:

> **사람이 준비하는 것은 raw video path + caption CSV이고, anchor/source window, target window, condition video, mask, relative geometry는 학습 파이프라인 안에서 on-the-fly 생성한다.**

이번 개정에서는 “무엇을 준비하느냐”보다 **“어떤 순서로 어떤 좌표계에서 sample을 만들 것이냐”**를 더 자세히 고정한다.

---

## 2. 외부에서 준비할 데이터 규격

## 2.1 CSV 컬럼 alias

외부 CSV는 아래 2가지 스타일을 모두 허용한다.

| 의미 | 허용 컬럼명 |
| --- | --- |
| 비디오 경로 | `video_path` 또는 `video` |
| 캡션 | `caption` 또는 `prompt` |
| optional id | `id` |
| optional split | `split` |

### 내부 canonical key
로더 내부에서는 항상 아래 2개로 정규화한다.

```text
video
prompt
```

예:

```csv
video_path,caption
openvid_1080p/000001.mp4,"A panda walking slowly in the snow"
openvid_1080p/000002.mp4,"A drone shot of a mountain lake at sunrise"
```

---

## 2.2 raw video 보존 원칙

원본 비디오는 가능한 한 원래 해상도(예: 1080p)로 보존한다.

v1 원칙:
- 원본 파일을 미리 512×512로 재인코딩하지 않는다.
- dataset loader 단계에서 center crop으로 내용을 버리지 않는다.
- 필요한 경우에만 **aspect-preserving resize**를 하고, spatial crop/window sampling은 그 뒤 `OutpaintSampleBuilder`가 담당한다.

이유:
- outpainting은 “frame 전체를 줄여놓고 학습”하는 문제가 아니라,
  **큰 frame 안에서 source/target geometry를 샘플링하는 문제**다.

---

## 3. `UnifiedDataset`를 어떻게 사용할지

## 유지할 것
- `diffsynth.core.UnifiedDataset`
- CSV/JSON metadata loading 로직
- `base_path + metadata_path + data_file_keys` 구조

## 그대로 쓰지 않을 것
- `UnifiedDataset.default_video_operator()`
- `LoadVideo(..., frame_processor=ImageCropAndResize(...))` 조합

### 왜 그대로 쓰면 안 되는가
stock operator는:
1. 비디오 prefix 쪽에서만 frame을 가져오고
2. loader 단계에서 resize + center crop을 수행한다.

하지만 outpainting v1은:
1. **81-frame random temporal clip**이 필요하고
2. spatial geometry를 **crop 이전의 working frame**에서 샘플링해야 한다.

### 따라서 v1 권장 구조
loader는 아래 두 일만 한다.

1. raw video path -> **81-frame random clip**
2. 필요하면 max_pixels cap만 적용하는 **aspect-preserving resize**

그 다음 spatial sample 생성은 `OutpaintSampleBuilder`가 한다.

---

## 4. loader 단계의 실제 책임

loader 단계의 출력은 **아직 outpainting sample이 아니다.**

### loader가 만들어야 하는 것
- `video`: list[PIL.Image], length=81
- `prompt`: str
- optional `id`, `split`

### loader가 아직 만들지 말아야 하는 것
- `target_video`
- `anchor_video`
- `condition_video`
- `condition_mask_video`
- `relative_position`

### 추천 loader contract

```text
CSV row
↓
video path alias normalize (video_path/video -> video)
caption alias normalize (caption/prompt -> prompt)
↓
LoadVideoRandomClip(num_frames=81, random_start=True)
↓
ResizeByMaxPixelsNoCrop(optional, keep aspect, quantize to 32)
↓
data = {video: list[PIL], prompt: str, ...}
```

---

## 5. 용어를 먼저 고정

이 문서에서는 아래 용어를 혼용하지 않는다.

| 용어 | 의미 |
| --- | --- |
| `anchor_window` / `source_window` | known source 전체 직사각형 window |
| `target_window` | diffusion이 복원하는 직사각형 target window |
| `known_region` | target 내부에서 source와 겹치는 부분 |
| `condition_video` | target canvas와 같은 크기이며 known region만 남긴 video |
| `condition_mask_video` | `condition_video`의 binary mask (`1=known`) |
| `loss_mask_video` | unknown region mask (`1=unknown`) |

**anchor_window = source_window** 로 본다.

---

## 6. training sample의 최종 구성

한 training sample은 개념적으로 아래 항목을 가져야 한다.

| key | 의미 |
| --- | --- |
| `video` | loader가 가져온 raw 81-frame clip (list[PIL]) |
| `prompt` | caption |
| `target_video` | 최종 model target pixel video |
| `anchor_video` | LE 입력용 anchor/source pixel video |
| `condition_video` | target canvas 안에서 known overlap만 남긴 pixel video |
| `condition_mask_video` | `1=known`, `0=unknown` binary mask |
| `loss_mask_video` | `1=unknown`, `0=known` binary mask |
| `relative_position` | `[dy, dx, anchor_h, anchor_w, target_h, target_w]` |
| `sample_meta` | debug용 window 좌표 / scale / direction 정보 |

### `sample_meta` 권장 필드
`sample_meta`는 사람이 sample을 다시 설명할 수 있을 정도의 최소 좌표 정보를 가져야 한다.

권장 필드:
- `working_frame_size`
- `target_window_working = (top, left, height, width)`
- `anchor_window_working = (top, left, height, width)`
- `target_resize_scale = (scale_y, scale_x)`
- `anchor_window_target_local = (top, left, height, width)`
- `overlap_window_target_local`
- `direction_tag` (left/right/up/down/diag 등)

이 정보가 있으면 sample 시각화와 geometry bug 추적이 쉬워진다.

---

## 7. training sample 생성 알고리즘

## 7.1 핵심 철학

학습은 단순히 “frame 전체를 복원”하는 게 아니라,

> **source(anchor)가 이미 주어졌고, 그 source와 상대 위치가 있는 target window를 복원하는 문제**

로 정의한다.

즉 FYC의 problem setup은 유지하되, output은 Wan latent/video contract에 맞춘다.

---

## 7.2 Step A — working clip 확보

입력은 loader가 준 `video: list[PIL]`, 길이 81다.

v1 규칙:
- 81-frame clip 전체에 대해 **같은 spatial geometry**를 쓴다.
- 즉 한 sample 안에서는 `anchor_window`와 `target_window`가 모든 frame에 동일하게 적용된다.

이 규칙 덕분에:
- `condition_mask_video`가 전 frame에 동일해지고
- latent/time mask도 단순해진다.

---

## 7.3 Step B — target window 샘플링

`target_window`는 working clip의 각 frame 위에서 동일한 위치/크기를 가진다.

### v1 고정점
- 최종 target window shape = **1:1 square**
- 최종 model window resolution = **512×512**
- 하지만 working clip 위에서의 `target_window`는 **그보다 큰 해상도일 수 있다**
- 마지막에만 512×512로 resize 한다.

### 중요한 규칙
`target_window`의 working-space 경계는 **16px grid** 에 정렬한다.

---

## 7.4 Step C — anchor/source window 샘플링

`anchor_window`는 `target_window`와 같은 좌표계에서 정의되는 source rectangle이다.

### v1에서 허용하는 경우
- anchor가 target보다 **작을 수 있다**
- 비슷할 수 있다
- **더 클 수도 있다**

이 규칙이 필요한 이유:
- inference round 0 에서는 source가 tile보다 작을 수 있고
- round n>0 에서는 previous canvas(anchor)가 tile보다 커질 수 있기 때문이다.

### 추가 규칙
- anchor와 target은 반드시 **non-empty overlap**을 가져야 한다.
- overlap이 너무 작아 known region이 거의 없으면 sample을 버린다.
- anchor 경계도 **16px grid** 에 정렬한다.

---

## 7.5 Step D — target crop과 anchor crop 생성

### target_video
1. working clip에서 `target_window`를 crop
2. 모든 frame에 대해 동일한 resize transform으로 **512×512** 로 맞춤
3. 이것이 `target_video`

### anchor_video
1. working clip에서 `anchor_window`를 crop
2. LE 입력용 fixed encoder size로 resize
3. v1 default: **512×512**

즉 `anchor_video`는 LE용 고정 해상도 입력이고,
**원래 anchor의 실제 크기 정보는 `relative_position`이 따로 보존**한다.

---

## 7.6 Step E — target-local 좌표계로 anchor를 다시 표현

`relative_position`과 `condition_mask_video`는 **target-local 좌표계**에서 계산한다.

### 이유
실제 model이 보는 target canvas는 512×512이고,
condition/mask/loss도 이 해상도 기준으로 정의되기 때문이다.

### 좌표 변환 개념
working-space에서:
- `target_window = (yt, xt, Ht, Wt)`
- `anchor_window = (ya, xa, Ha, Wa)`

이라면, target을 512×512로 resize 하는 scale을 적용해
anchor도 target-local 좌표로 맵핑한다.

개념적으로:

```python
scale_y = 512 / Ht
scale_x = 512 / Wt
anchor_top_local  = round((ya - yt) * scale_y)
anchor_left_local = round((xa - xt) * scale_x)
anchor_h_local    = round(Ha * scale_y)
anchor_w_local    = round(Wa * scale_x)
```

이 값으로:
- known overlap
- `condition_mask_video`
- `relative_position`
을 계산한다.

---

## 7.7 Step F — `condition_mask_video` 생성

`condition_mask_video`는 target canvas와 같은 해상도/길이의 binary mask다.

### semantics (고정)
- `1 = known`
- `0 = unknown`

### 생성 규칙
- target-local anchor rect와 target canvas의 intersection만 known으로 표시
- v1에서는 same geometry over all frames이므로,
  **spatial mask 1장을 만들고 81 frame에 그대로 repeat** 한다.

---

## 7.8 Step G — `condition_video` 생성

training에서는 GT target이 있으므로,
`condition_video`는 복잡한 warp 없이 아래처럼 만든다.

```python
condition_video = target_video * condition_mask_video
```

### 왜 이게 맞는가
training에서는 source와 target이 같은 원본 clip에서 나왔으므로,
target 내부 known overlap의 정답 픽셀은 이미 `target_video` 안에 있다.

즉 `condition_video`는
- target canvas와 동일한 해상도이고
- known overlap만 실제 픽셀을 가지며
- unknown 영역은 0 이다.

이것이 이후 VAE encode되어 `condition_latents`가 된다.

---

## 7.9 Step H — `loss_mask_video`와 `relative_position`

### `loss_mask_video`

```python
loss_mask_video = 1 - condition_mask_video
```

semantics:
- `1 = unknown`
- `0 = known`

### `relative_position`

최종 규격:

```text
[dy, dx, anchor_h, anchor_w, target_h, target_w]
```

여기서:
- `dy = target_center_y - anchor_center_y`
- `dx = target_center_x - anchor_center_x`
- `anchor_h, anchor_w` = **target-local 좌표계에서의 anchor size**
- `target_h, target_w` = 기본적으로 `512, 512`

---

## 8. inference와 맞추기 위해 training에서 반드시 유지해야 하는 점

| 항목 | training에서의 정의 | inference에서의 대응 |
| --- | --- | --- |
| anchor | raw clip에서 샘플링한 source window 전체 | current round의 known canvas 전체 |
| target | 1개 target tile/window | current tile window |
| condition signal | target 안 known overlap만 남긴 video | tile crop 안 known overlap만 남긴 video |
| mask semantics | known=1 | known=1 |
| geometry | target-local 6D | tile-local 6D |
| layout source | anchor_video | round anchor video |

이 표가 깨지면 학습/추론 mismatch가 생긴다.

---

## 9. v1에서 하지 않을 것

1. loader 단계의 center crop
2. sample builder 이전 cache 의존
3. per-frame moving geometry
4. SAM semantic mask
5. source/target/window 경계를 16px grid와 무관하게 샘플링하는 것

---

## 10. 이 문서의 핵심 결론

1. raw CSV는 `video_path/caption` 또는 `video/prompt` 둘 다 허용
2. `UnifiedDataset`는 metadata reader로만 재사용
3. spatial sample 생성은 loader가 아니라 `OutpaintSampleBuilder`가 담당
4. `anchor_video`는 LE 입력, `condition_video`는 masked target, `relative_position`은 geometry 정보로 역할 분리
5. `condition_mask`는 `known=1`로 고정
6. `relative_position`은 working-space가 아니라 **target-local resized 좌표계**에서 계산
7. v1 sample geometry는 81 frame 전체에 대해 동일
8. 모든 spatial 경계는 16px grid에 정렬

