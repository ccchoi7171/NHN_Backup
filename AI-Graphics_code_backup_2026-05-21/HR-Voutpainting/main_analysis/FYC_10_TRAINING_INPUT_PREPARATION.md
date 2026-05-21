# FYC 학습 입력 준비 절차

## 1. 이 문서가 답하는 질문

> **비디오와 캡션을 입력으로 넣으면, FYC가 어떤 절차를 통해 학습에 필요한 세부 input(anchor, target, mask, SAM input, relative position 등)을 마련하는가?**

핵심 결론부터 말하면:

- 사람이 **직접 준비해야 하는 것**은 주로 `비디오 파일 + 캡션 CSV + pretrained weights`다.
- 학습에 필요한 세부 구조물인
  - 64-frame clip
  - resize / crop된 학습 clip
  - anchor window
  - target window
  - overlap mask
  - relative position
  - SAM용 anchor tensor
  는 **학습 중 코드가 자동 생성**한다.

---

## 2. 외부에서 직접 준비해야 하는 입력

### 2.1 CSV

데이터셋은 CSV에서 아래 컬럼 조합을 읽는다.

- 비디오 키: `videoid` 또는 `path`
- 텍스트 키: `name` 또는 `qwen_response`

근거:
- `FYC/animatediff/data/dataset.py:87-108`

즉 의미상 “video path + caption”이지만, **컬럼명은 코드가 기대하는 이름으로 맞춰야 한다.**

### 2.2 비디오 파일

- CSV의 `videoid/path` 값으로 비디오 파일을 찾는다.
- 값에 확장자가 없으면 `.mp4`를 자동으로 붙인다.

근거:
- `FYC/animatediff/data/dataset.py:105-108`

### 2.3 pretrained weights / checkpoint

기본 학습 config는 아래 입력을 요구한다.

- Stable Diffusion 2.1 base
- motion checkpoint (`checkpoint-40000.ckpt` 등)
- SAM checkpoint (`sam_vit_b_01ec64.pth`)

근거:
- `FYC/train_outpainting-SAM.yaml:1-5`
- `FYC/train_outpainting-SAM.yaml:117-118`
- `FYC/train.py:194-215`

---

## 3. 학습용 sample 생성의 전체 흐름

## 3.1 high-level flow

```text
CSV row(videoid/name)
↓
비디오 로드
↓
64-frame temporal sample 선택
↓
Resize + CenterCrop + Normalize
↓
anchor / target / mask / relative_position 생성
↓
anchor를 SAM 입력용 tensor로 변환
↓
target / masked target을 latent로 인코딩
↓
noisy latent + mask + masked latent = 9ch 입력 조립
↓
text + SAM-derived layout token + RRE + fps 조건과 함께 UNet 학습
```

---

## 4. 단계별 상세 절차

## 4.1 비디오 로드 + temporal crop

학습 sample의 첫 단계는 `VideoDatasetFull.get_batch()`다.

핵심 동작:

1. CSV row에서 `videoid/path`, `name/qwen_response`를 읽음
2. `VideoReader`로 비디오를 연다
3. `dynamic_fps=True`면 stride를 `2~16` 사이에서 랜덤 샘플링
4. 그 stride로 frame list를 만든다
5. 길면 랜덤 시작점에서 **64프레임**을 잘라 쓴다
6. 짧으면 stride를 줄이고, 그래도 부족하면 마지막 프레임을 복제한다

근거:
- `FYC/animatediff/data/dataset.py:111-145`

### 핵심 해석

즉, FYC 학습은 **비디오를 미리 64프레임 clip들로 잘라둘 필요가 없다.**
원본 비디오만 있으면 dataset이 학습 시점에 자동으로 sample을 뽑는다.

---

## 4.2 기본 공간 전처리

temporal crop 뒤에 dataset은 clip 전체에 아래 전처리를 적용한다.

```python
Resize(sample_size[0])
CenterCrop(sample_size)
Normalize(mean=0.5, std=0.5)
```

기본 config:
- `sample_size = [1440, 2560]`

근거:
- `FYC/train_outpainting-SAM.yaml:54-56`
- `FYC/animatediff/data/dataset.py:80-84`

### 주의

이 단계는 “원본 비디오를 공통 학습 canvas 위로 맞추는 과정”이다.
다만 나중의 anchor/target 샘플링 과정에서 **조건을 만족시키려고 추가 resize가 한 번 더 들어갈 수 있다.**

근거:
- `FYC/animatediff/utils/video_mask.py:85-114`

---

## 4.3 anchor / target / mask / relative position 생성

이 단계의 중심 함수는 `get_anchor_target(...)`다.

파일:
- `FYC/animatediff/utils/video_mask.py:71-147`

### 입력

- 전처리된 clip tensor: `[B, F, C, H, W]` 또는 `[F, C, H, W]`
- config의 `anchor_target_sampling`

config 예:
- target size: `512×512`
- dynamic anchor size: true
- anchor size range: 사실상 `512~1440`
- overlap_ratio 사용

근거:
- `FYC/train_outpainting-SAM.yaml:64-75`

### 실제 내부 계산

1. `target_size = [512, 512]`
2. `dynamic_anchor_size=True`면 anchor 높이/너비를 랜덤 샘플링
3. `overlap_ratio`가 있으면:
   - target과 anchor의 상대 offset을 샘플링
   - 필요한 최소 canvas 크기를 계산
   - clip을 그 크기로 한 번 더 resize
   - anchor는 새 canvas 중심에 놓고
   - target은 anchor 기준 상대 위치에 놓음
4. anchor와 target의 겹치는 영역을 계산
5. target 내부에서 known overlap만 `mask=0`, 나머지는 `mask=1`
6. 6D relative position 생성

근거:
- `FYC/animatediff/utils/video_mask.py:83-145`

### 생성되는 텐서

| 텐서 | 의미 |
| --- | --- |
| `anchor_pixels_values` | source / known reference 역할 |
| `target_pixels_values` | diffusion이 직접 학습하는 target clip |
| `mask` | target 내부 known/unknown 분할 |
| `relative_position` | anchor-target 상대 기하 6D 벡터 |

### relative_position의 정확한 정의

```text
[
  target_center_y - anchor_center_y,
  target_center_x - anchor_center_x,
  anchor_h,
  anchor_w,
  target_h,
  target_w
]
```

근거:
- `FYC/animatediff/utils/video_mask.py:144-145`

---

## 4.4 dataset 단계에서 sample dict 조립

`__getitem__`은 위 구조물을 sample dict로 묶는다.

근거:
- `FYC/animatediff/data/dataset.py:164-198`

실질적인 sample 구성:

| key | 설명 |
| --- | --- |
| `pixel_values` | resize/crop/normalize된 원 clip |
| `text` / `ori_text` | 캡션 |
| `fps` | 실제 sample stride |
| `video_length` | 현재 sample frame 수 |
| `videoid` | 비디오 식별자 |
| `anchor_pixels_values` | anchor clip |
| `target_pixels_values` | target clip |
| `mask` | target mask |
| `relative_position` | 6D 상대 위치 |
| `image_tensors_sam` | anchor frame의 SAM 전처리 결과 |

---

## 4.5 SAM 입력 준비

dataset은 선택적으로 anchor frames를 SAM 입력 형태로 미리 바꾼다.

절차:

1. `anchor_pixels_values`를 `[-1,1] -> [0,255]` RGB로 복원
2. frame마다 `SAMProcessor.apply_image(image)`
3. tensor stack으로 `image_tensors_sam` 생성

근거:
- `FYC/animatediff/data/dataset.py:181-186`

이 결과는 train step에서 바로 재사용될 수 있고,
없으면 train step에서 다시 만든다.

근거:
- `FYC/train.py:567-587`

---

## 5. train step에서 학습용 세부 input 완성

## 5.1 target clip 선택

outpaint 모드에서는 학습 대상이 full clip이 아니라 `target_pixels_values`다.

근거:
- `FYC/train.py:477-485`

즉 dataset이 만든 target window clip이 실제 diffusion target으로 들어간다.

## 5.2 masked target 생성

```python
pixel_values_masked = pixel_values.clone() * (mask < 0.5)
```

근거:
- `FYC/train.py:486-487`

해석:
- known overlap(`mask==0`)만 남기고
- unknown region은 0으로 가린다

## 5.3 VAE latent 인코딩

두 경로를 따로 인코딩한다.

1. `target_pixels_values -> latents`
2. `pixel_values_masked -> latents_masked`

근거:
- `FYC/train.py:489-516`

## 5.4 diffusion 입력 조립

그 다음:

1. `latents`에 noise 추가 -> `noisy_latents`
2. `mask`를 latent 해상도로 resize
3. 세 개를 채널 concat

```text
4ch noisy target latent
+ 1ch binary mask
+ 4ch masked target latent
= 9ch
```

근거:
- `FYC/train.py:518-535`
- `FYC/animatediff/models/unet.py:113-117`

---

## 6. 학습에 실제로 들어가는 조건 정보

학습 step에서 UNet이 받는 조건은 단순 caption만이 아니다.

## 6.1 text

- CLIP tokenizer / text encoder
- `batch['text']` 사용

근거:
- `FYC/train.py:540-544`

## 6.2 SAM-derived layout feature

- anchor frame들에서 SAM embedding 추출
- frame batch 8개 단위로 처리

근거:
- `FYC/train.py:559-587`

## 6.3 fps condition

- dataset의 `fps`는 실제 sample stride다
- UNet time embedding에 추가된다

근거:
- `FYC/animatediff/data/dataset.py:190`
- `FYC/animatediff/models/unet.py:141-144,496-501`

## 6.4 relative position

- dataset이 만든 6D vector
- config의 `WithAdapter` 경로로 embedding되어 layout token branch에 더해진다

근거:
- `FYC/train.py:603-610`
- `FYC/animatediff/models/unet.py:130-133,534-545`

---

## 7. “비디오와 캡션만 있으면 되는가?”에 대한 정확한 답

## 예

**핵심 학습 sample 생성 자체는 비디오와 캡션만 있으면 코드가 알아서 한다.**

즉 별도로 사람이 준비하지 않아도 되는 것:

- 64-frame clip 파일들
- anchor crop 파일들
- target crop 파일들
- mask 파일들
- relative position 파일들
- SAM preprocessed anchor tensor 파일들

## 아니오

다만 아래는 사람이 준비해야 한다.

- CSV 컬럼명 형식 맞추기
- 비디오 파일 경로 정리
- pretrained model / checkpoint
- SAM checkpoint
- 충분한 GPU 메모리

---

## 8. 이후 DiT migration을 위해 보존해야 하는 contract

Wan2.1 DiT로 옮길 때도 아래 계약은 최대한 유지하는 편이 좋다.

1. **문제 정의**
   - full frame generation이 아니라 **known/unknown-conditioned target completion**
2. **공간 관계 표현**
   - crop 좌표 raw value 대신 **6D relative geometry**
3. **reference 입력**
   - anchor region을 **고정 길이 condition token**으로 압축
4. **입력 구성**
   - target latent / known mask / known-content latent를 분리해서 모델에 알림

즉 U-Net을 버리더라도, **학습 sample이 의미하는 문제 구성은 버리면 안 된다.**
