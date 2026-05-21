# FYC의 LE / RRE / Layout Attention 구조

## 1. 이 문서가 답하는 질문

> **FYC의 핵심 방법론인 LE(Layout Encoder)와 RRE(Relative Region Embedding)는 실제 코드에서 어떻게 구현되어 있는가?**

이 문서에서는 이름 자체보다 **실제 코드 경로와 텐서 흐름**을 기준으로 설명한다.

중요한 전제:

- 코드에는 “LE”, “RRE”, “Layout Attention”이라는 이름의 클래스가 그대로 있지는 않다.
- 하지만 기능적으로 대응되는 경로는 분명히 존재한다.

---

## 2. 구현 대응표

| 논문/개념 이름 | 코드에서 대응되는 실체 |
| --- | --- |
| LE (Layout Encoder) | `anchor -> SAM feature -> TemporalProjection -> Resampler` |
| RRE (Relative Region Embedding) | `relative_position(6D) -> Timesteps -> TimestepEmbedding` |
| LE + RRE fusion | released config에서는 `WithAdapter` 경로로 `ip_tokens + add_cond_emb` |
| Layout Attention | `IPCrossAttention`의 adapter/layout branch |

핵심 파일:

- `FYC/animatediff/models/unet.py`
- `FYC/animatediff/models/resampler.py`
- `FYC/animatediff/models/attention.py`
- `FYC/animatediff/utils/video_mask.py`
- `FYC/animatediff/pipelines/pipeline_animation_inference.py`

---

## 3. LE: Layout Encoder 경로

## 3.1 LE의 입력

LE가 받는 원재료는 **anchor clip**이다.

- 학습: `anchor_pixels_values`
  - `FYC/train.py:479-483,559-587`
- 추론: current round의 known source region에서 잘라낸 `anchor_pixels_values`
  - `FYC/animatediff/pipelines/pipeline_animation_inference.py:553-560,585-599`

즉 LE는 target이 아니라 **known source region**을 본다.

---

## 3.2 SAM feature extraction

released config는 `image_encoder_name: 'SAM'`을 사용한다.

근거:
- `FYC/train_outpainting-SAM.yaml:117-118`

학습/추론 모두 anchor frames를 아래처럼 처리한다.

1. `[-1,1]` tensor를 `uint8 RGB`로 복원
2. `SAMProcessor.apply_image(image)`
3. `SAMpredictor.get_image_embedding()`
4. frame별 spatial feature를 `[F, HW, C]` 꼴로 정리

학습 경로:
- `FYC/train.py:562-587`

추론 경로:
- `FYC/animatediff/pipelines/pipeline_animation_inference.py:368-386`

### 출력 형식

SAM 경로의 중간 출력은 대략:

```text
[B, F, HW, C]
```

형태로 생각하면 된다.

---

## 3.3 TemporalProjection

SAM feature는 frame별 feature라서 그대로는 temporal relation이 약하다.
그래서 FYC는 `TemporalProjection`을 둔다.

정의:
- `FYC/animatediff/models/resampler.py:194-260`

UNet 쪽 연결:
- `FYC/animatediff/models/unet.py:156-171,518-525`

### 입력

```text
reference_images_clip_feat ~ [B, F, D, C]
```

여기서:
- `F`: frame 수
- `D`: frame당 spatial token 수
- `C`: feature width

### 내부 계산

1. SAM feature면 spatial compression용 `Conv2d(stride=4)`를 먼저 적용할 수 있음
   - `FYC/animatediff/models/resampler.py:197-200,231-237`
2. 그 뒤 `b f d c -> (b d) f c`로 바꿔 **각 spatial 위치별 temporal self-attention**
   - `FYC/animatediff/models/resampler.py:239-257`
3. 필요하면 평균 pooling으로 시간축 압축
   - `FYC/animatediff/models/resampler.py:246-259`

### 출력

TemporalProjection의 출력은 다시

```text
[B, F', D', C']
```

형태이며, 이후 Resampler가 받는다.

### 해석

즉 LE의 첫 번째 역할은:

> “anchor clip의 frame별 dense feature를 temporal-aware feature sequence로 바꾸는 것”

이다.

---

## 3.4 Resampler

정의:
- `FYC/animatediff/models/resampler.py:83-160`

UNet 연결:
- `FYC/animatediff/models/unet.py:161-170,526-533`

### 입력

TemporalProjection 뒤의 feature sequence

```text
x ~ [B, N, C]
```

### 핵심 아이디어

Resampler는 dense sequence를 직접 cross-attend하지 않고,
학습 가능한 latent query bank(`num_queries`)를 두고
Perceiver-style attention으로 **고정 길이 token set**으로 압축한다.

### 계산 흐름

1. learnable latent queries 준비
   - `self.latents`
2. 입력 feature를 `proj_in`
3. `PerceiverAttention(x, latents)` 반복
4. 최종 `proj_out + norm_out`

근거:
- `FYC/animatediff/models/resampler.py:104-160`

### 출력

released config:
- `num_tokens = 64`
- `image_cross_attention_dim = 1024`

근거:
- `FYC/train_outpainting-SAM.yaml:20-25`

따라서 LE의 최종 출력은 대략:

```text
ip_tokens ~ [B, 64, 1024]
```

로 이해하면 된다.

### 해석

즉 LE 전체는:

```text
anchor clip
-> SAM dense feature
-> temporal mixing / compression
-> fixed-size layout token bank
```

구조다.

---

## 4. RRE: Relative Region Embedding

## 4.1 RRE의 입력

RRE는 anchor와 target의 상대 관계를 6개 숫자로 요약한 벡터를 받는다.

학습에서는:
- `FYC/animatediff/utils/video_mask.py:144-145`

추론 tile path에서는:
- `FYC/animatediff/pipelines/pipeline_animation_inference.py:790-791`

### 학습용 6D tuple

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

### 추론용 6D tuple

```text
[
  tile_start_y - anchor_start_y,
  tile_start_x - anchor_start_x,
  original_h,
  original_w,
  tile_h,
  tile_w
]
```

학습과 추론 모두 본질은 같다:

> “현재 생성하려는 target/window가 anchor 기준으로 어디에 있고, 양쪽 크기가 얼마인가?”

---

## 4.2 RRE embedding 계산

RRE embedding은 `UNet3DConditionModel.forward` 안에서 수행된다.

설정:
- `use_relative_postions: "WithAdapter"`
  - `FYC/train_outpainting-SAM.yaml:17-25`

정의:
- `FYC/animatediff/models/unet.py:125-139`

실제 forward 경로:
- `FYC/animatediff/models/unet.py:489-494,526-539`

### 계산 방식

1. 6D scalar vector를 flatten
2. `Timesteps(...)`로 scalar별 sinusoidal-style projection
3. 이어서 `TimestepEmbedding(...)`으로 MLP projection

released config의 `WithAdapter`에서는 최종 차원이:

```text
image_cross_attention_dim
```

이다.

### 출력 형태

`WithAdapter` 경로에서는

```text
add_cond_emb ~ [B, 1, image_cross_attention_dim]
```

근거:
- `FYC/animatediff/models/unet.py:534-539`

---

## 5. LE + RRE fusion

released config의 핵심은 `WithAdapter`다.

즉 RRE는 time embedding에 들어가는 게 아니라,
**layout token bank 쪽에 더해진다.**

정확한 코드:
- `FYC/animatediff/models/unet.py:534-539`

```python
ip_tokens = ip_tokens + add_cond_emb
```

### 의미

LE는 “anchor가 어떤 layout feature를 갖는가”를 만든다.
RRE는 “그 layout을 target 기준 어디서 읽어야 하는가”를 bias로 준다.

즉 fused token은 다음 의미를 갖는다.

> **anchor의 visual/layout information + 현재 target/window의 상대 위치 정보**

---

## 6. Layout Attention: 어디서 어떻게 쓰이나

## 6.1 UNet 내부 연결

UNet forward는 최종적으로 text encoder hidden states 뒤에 `ip_tokens`를 붙인다.

근거:
- `FYC/animatediff/models/unet.py:540-545`

즉 encoder states는 개념적으로:

```text
[text tokens | layout tokens]
```

꼴이 된다.

---

## 6.2 실제 attention은 하나가 아니라 두 갈래

중요한 부분은 `IPCrossAttention`이다.

정의:
- `FYC/animatediff/models/attention.py:20-149`

block wiring:
- `FYC/animatediff/models/attention.py:369-383,463-473`

### 동작 방식

`IPCrossAttention.forward(...)`는 들어온 encoder states를 다시:

1. text encoder states
2. appended ip/layout token states

로 분리한다.

근거:
- `FYC/animatediff/models/attention.py:65-72`

그리고 같은 query에 대해:

1. **일반 text cross-attention**
2. **layout/ip token attention**

을 **따로 계산한 뒤 더한다.**

근거:
- text branch: `FYC/animatediff/models/attention.py:95-118`
- layout branch: `FYC/animatediff/models/attention.py:121-141`

즉 layout attention은 구현상:

> **text cross-attention에 병렬로 달린 별도 attention branch**

다.

이건 이후 DiT에 옮길 때 매우 중요하다.

---

## 7. 전체 계산 그래프 요약

## 7.1 training / inference 공통 개념도

```text
anchor_pixels_values
-> SAM feature extraction
-> TemporalProjection
-> Resampler
-> layout tokens (ip_tokens)

relative_position(6D)
-> Timesteps
-> TimestepEmbedding
-> add_cond_emb

ip_tokens + add_cond_emb
-> fused layout tokens

text tokens + fused layout tokens
-> IPCrossAttention
   - text branch attention
   - layout branch attention
-> sum
```

---

## 8. 입력 / 출력 / 계산을 한 표로

| 모듈 | 입력 | 출력 | 핵심 계산 |
| --- | --- | --- | --- |
| SAM encoder path | anchor frames | dense frame features | known source layout 추출 |
| `TemporalProjection` | `[B,F,D,C]` | temporally mixed sequence | temporal self-attn + optional compression |
| `Resampler` | dense sequence | fixed token bank | Perceiver-style latent query 압축 |
| RRE embedding | 6D geometry | `[B,1,C]` bias | sinusoidal/timestep projection + MLP |
| LE+RRE fusion | layout token + geometry bias | fused layout token | add (`WithAdapter`) |
| `IPCrossAttention` | query + text tokens + layout tokens | attended hidden states | text attn + layout attn 병렬합 |

---

## 9. 이후 DiT migration을 위해 보존해야 하는 핵심

U-Net 세부 구현을 그대로 복제할 필요는 없지만,
다음 네 가지는 FYC의 본질이라서 보존하는 편이 좋다.

1. **anchor visual/layout feature를 고정 길이 token bank로 압축**
2. **target-relative geometry를 6D compact code로 유지**
3. **geometry를 layout token 쪽에 fusion**
4. **main attention과 병렬이거나 인접한 layout-specific attention branch를 둠**

즉 “LE -> token bank, RRE -> geometry bias, LayoutAttn -> 별도 branch”라는 구조가 핵심이다.
