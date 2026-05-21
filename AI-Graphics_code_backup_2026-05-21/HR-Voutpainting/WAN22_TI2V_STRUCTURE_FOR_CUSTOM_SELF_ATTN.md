# Wan2.2-TI2V-5B 학습/추론 구조 정리 (custom self-attn 병렬분기 관점)

작성 기준:
- 로컬 코드베이스: `Stereoscopic/repos/HR-Voutpainting/diffsynth`
- 목적: **Wan2.2-TI2V-5B에서 self-attention 경로에 내가 만든 custom attention branch를 병렬로 삽입**하려는 경우, 학습 구조와 추론 구조를 빠르게 파악할 수 있도록 정리

---

## 1. 핵심 결론

### 결론 1
`Wan2.2-TI2V-5B`의 학습/추론 핵심은 모두 **같은 `WanModel` / `DiTBlock` / `model_fn_wan_video()` 경로**를 탄다.

- 모델 클래스: `diffsynth.models.wan_video_dit.WanModel`
- block 클래스: `diffsynth.models.wan_video_dit.DiTBlock`
- 실제 denoising forward: `diffsynth/pipelines/wan_video.py::model_fn_wan_video`

즉, **`SelfAttention` 또는 `DiTBlock.forward()` 안에 custom branch를 넣으면 학습과 추론 둘 다 자동으로 영향**을 받는다.

### 결론 2
`Wan2.2-TI2V-5B`의 TI2V 특성은 block 자체보다 **conditioning 방식**에 있다.

특히:
- `input_image`를 **CLIP branch로 넣는 게 아니라**
- `VAE latent`로 encode해서 **첫 frame latent에 fuse**하고
- timestep도 **first frame과 나머지 frame을 분리**해서 처리한다.

그래서 네가 self-attn을 건드려도, TI2V 특유의 동작은 **pipeline 쪽 latent/timestep 경로**를 함께 이해해야 한다.

---

## 2. 관련 핵심 파일

### 실행 / 학습 엔트리
- `diffsynth/examples/wanvideo/model_training/full/Wan2.2-TI2V-5B.sh`
- `diffsynth/examples/wanvideo/model_training/train.py`

### 파이프라인 / loss / inference
- `diffsynth/diffsynth/pipelines/wan_video.py`
- `diffsynth/diffsynth/diffusion/loss.py`
- `diffsynth/diffsynth/diffusion/training_module.py`

### 모델 / block / attention
- `diffsynth/diffsynth/models/wan_video_dit.py`
- 특히
  - `SelfAttention`
  - `DiTBlock`
  - `WanModel`

### 모델 설정
- `diffsynth/diffsynth/configs/model_configs.py`

---

## 3. Wan2.2-TI2V-5B 모델 설정상 특징

`diffsynth/diffsynth/configs/model_configs.py:291-295`

```python
{'has_image_input': False,
 'patch_size': [1, 2, 2],
 'in_dim': 48,
 'dim': 3072,
 'ffn_dim': 14336,
 'freq_dim': 256,
 'text_dim': 4096,
 'out_dim': 48,
 'num_heads': 24,
 'num_layers': 30,
 'eps': 1e-06,
 'seperated_timestep': True,
 'require_clip_embedding': False,
 'require_vae_embedding': False,
 'fuse_vae_embedding_in_latents': True}
```

의미:
- `dim=3072`, `num_heads=24`, `num_layers=30`
- **self-attn / cross-attn / MLP로 구성된 30개 DiT block 반복 구조**
- `require_clip_embedding=False`
  - 입력 이미지를 CLIP token으로 context에 직접 붙이지 않음
- `require_vae_embedding=False`
  - old I2V류의 `y` concat branch를 직접 사용하지 않음
- `fuse_vae_embedding_in_latents=True`
  - **input_image를 VAE latent로 바꿔 첫 frame latent에 직접 삽입**
- `seperated_timestep=True`
  - 첫 frame conditioned latent와 나머지 noisy frame이 timestep에서 분리 취급됨

---

## 4. 학습 구조 (Wan2.2-TI2V-5B)

## 4.1 실행 스크립트

`diffsynth/examples/wanvideo/model_training/full/Wan2.2-TI2V-5B.sh:3-16`

핵심:
- 엔트리: `examples/wanvideo/model_training/train.py`
- `--trainable_models "dit"`
- `--extra_inputs "input_image"`

즉 기본 full training은 **`pipe.dit`만 학습**하고,
추가 입력으로 **각 샘플의 첫 frame을 `input_image`로 사용**한다.

---

## 4.2 학습 엔트리 구조

`diffsynth/examples/wanvideo/model_training/train.py:33-60`

1. `WanTrainingModule.__init__`
   - `WanVideoPipeline.from_pretrained(...)`로 pipeline 구성
   - `split_pipeline_units(...)`로 학습에 필요한 unit만 남김
   - `switch_pipe_to_training_mode(...)`로 scheduler training mode + freeze 설정

2. `trainable_models="dit"`일 때
   - `diffsynth/diffsynth/diffusion/training_module.py:275-279`
   - scheduler를 training mode로 두고
   - `pipe.freeze_except(["dit"])`

즉, 네가 `DiTBlock`이나 `SelfAttention` 안에 새 모듈을 추가하면,
그 모듈이 `pipe.dit` 하위에 달려 있는 한 **기본 trainable 대상에 포함**된다.

---

## 4.3 dataset -> inputs 구성

`diffsynth/examples/wanvideo/model_training/train.py:65-103`

### 핵심 로직
- `input_video = data["video"]`
- `height`, `width`, `num_frames`를 video에서 추출
- `extra_inputs == "input_image"`이면
  - `inputs_shared["input_image"] = data["video"][0]`

즉 **training sample의 첫 frame**이 TI2V conditioning image가 된다.

---

## 4.4 training에서 실행되는 pipeline unit 흐름

기본 unit 리스트는 `diffsynth/diffsynth/pipelines/wan_video.py:55-81`에 정의되어 있다.

Wan2.2-TI2V에서 핵심만 줄이면 대략 아래 순서다.

1. `WanVideoUnit_ShapeChecker`
   - `wan_video.py:363-372`
   - 입력 해상도/프레임 수 정규화

2. `WanVideoUnit_NoiseInitializer`
   - `wan_video.py:376-392`
   - latent noise 생성

3. `WanVideoUnit_PromptEmbedder`
   - `wan_video.py:427-450`
   - text prompt -> `context`

4. `WanVideoUnit_InputVideoEmbedder`
   - `wan_video.py:396-423`
   - GT video -> `input_latents`
   - training mode면 `latents=noise`, `input_latents=GT latent`

5. `WanVideoUnit_ImageEmbedderFused`
   - `wan_video.py:512-530`
   - `input_image` -> VAE encode -> `z`
   - `latents[:, :, 0:1] = z`
   - `first_frame_latents = z`
   - `fuse_vae_embedding_in_latents = True`

이게 TI2V의 핵심이다.

---

## 4.5 training loss 구조

`diffsynth/diffsynth/diffusion/loss.py:5-33`

학습 loss는 `FlowMatchSFTLoss`.

동작:
1. random timestep 샘플링
2. `input_latents`에 noise 추가 -> `latents`
3. training target 계산
4. `first_frame_latents`가 있으면
   - `latents[:, :, 0:1] = first_frame_latents`
   - 즉 첫 frame은 conditioning latent로 고정
5. `pipe.model_fn(...)` 호출 -> `noise_pred`
6. `first_frame_latents`가 있으면
   - `noise_pred = noise_pred[:, :, 1:]`
   - `training_target = training_target[:, :, 1:]`
7. 남은 frame들에 대해 MSE loss

### 의미
TI2V 학습은 **첫 frame을 복원 대상으로 직접 맞추지 않고**,
그 frame을 조건으로 고정한 뒤 **나머지 frame의 denoising 품질**을 학습한다.

네 custom self-attn branch도 결국 이 loss로 학습된다.

---

## 5. 추론 구조 (Wan2.2-TI2V-5B)

## 5.1 inference 진입점

`diffsynth/diffsynth/pipelines/wan_video.py:189-356`

`WanVideoPipeline.__call__()`이 메인 inference entry.

주요 입력:
- `prompt`
- `input_image`
- `height`, `width`, `num_frames`
- `num_inference_steps`
- `cfg_scale`

---

## 5.2 inference 전처리 unit 흐름

`wan_video.py:273-307`

`inputs_shared`, `inputs_posi`, `inputs_nega`를 만들고,
등록된 `self.units`를 순서대로 실행한다.

Wan2.2-TI2V에서 실질적으로 중요한 건:
- `ShapeChecker`
- `NoiseInitializer`
- `PromptEmbedder`
- `ImageEmbedderFused`

추론 시에는 GT `input_video`가 없을 수도 있으므로,
`InputVideoEmbedder`는 `input_video is None`이면 그냥 `latents=noise`만 둔다 (`wan_video.py:404-406`).

그 다음 `ImageEmbedderFused`가 `input_image`를 latent로 encode해서
**첫 frame latent를 강제로 condition**한다.

---

## 5.3 denoising loop

`wan_video.py:309-337`

inference는 scheduler timestep loop를 돈다.

매 step:
1. `timestep` 준비
2. `noise_pred_posi = self.model_fn(...)`
3. CFG 사용 시 negative branch와 합성
4. `scheduler.step(...)`으로 `latents` 업데이트
5. `first_frame_latents`가 있으면
   - 다시 `latents[:, :, 0:1] = first_frame_latents`

즉 TI2V 추론에서도 **첫 frame latent anchoring**이 매 step 유지된다.

---

## 5.4 실제 DiT forward 경로

실제 denoising 본체는 `diffsynth/diffsynth/pipelines/wan_video.py:1276-1599`의 `model_fn_wan_video()`.

Wan2.2-TI2V에서 중요한 부분만 요약하면:

### (1) separated timestep
`wan_video.py:1376-1389`

- `dit.seperated_timestep and fuse_vae_embedding_in_latents`이면
- 첫 frame 위치에는 timestep 0 성격,
- 나머지 위치에는 현재 diffusion timestep을 넣는 식으로 `t_mod` 생성

### (2) text context embedding
`wan_video.py:1391-1394`

- prompt context를 `dit.text_embedding(...)`으로 변환

### (3) image embedding branch 여부
`wan_video.py:1403-1408`

- TI2V-5B는
  - `require_vae_embedding=False`
  - `require_clip_embedding=False`
- 따라서 여기서는 `y` concat도 안 하고 `clip_feature` concat도 안 한다.

즉 TI2V conditioning의 핵심은 **여기 이전에 latent에 fused된 first frame**이다.

### (4) patchify
`wan_video.py:1410-1422`

- latent tensor -> patch embedding -> token sequence

### (5) RoPE freqs 구성
`wan_video.py:1432-1436`

- frame / height / width 3D rotary embedding 생성

### (6) transformer blocks
`wan_video.py:1517-1582`

- `for block_id, block in enumerate(dit.blocks):`
- 각 block에 대해
  - 기본: `gradient_checkpoint_forward(block, x, context, t_mod, freqs)`
  - 특수 branch(VAP/VACE/Animate/WanToDance)는 추가로 hook 가능

### (7) head + unpatchify
`wan_video.py:1585-1599`

- `dit.head(x, t)`
- `dit.unpatchify(...)`
- 예측 noise(latent velocity) 출력

---

## 6. DiT block 구조

`diffsynth/diffsynth/models/wan_video_dit.py:211-245`

```python
input_x = modulate(self.norm1(x), shift_msa, scale_msa)
x = self.gate(x, gate_msa, self.self_attn(input_x, freqs))
x = x + self.cross_attn(self.norm3(x), context)
input_x = modulate(self.norm2(x), shift_mlp, scale_mlp)
x = self.gate(x, gate_mlp, self.ffn(input_x))
```

의미:
1. AdaLN-style modulation된 `input_x` 생성
2. `self.self_attn(input_x, freqs)` 수행
3. gate를 통해 residual로 반영
4. cross-attn으로 text context 반영
5. FFN 수행

---

## 7. 네 목표(custom self-attn 병렬분기)에 가장 중요한 seam

## 7.1 가장 직접적인 seam: `DiTBlock.forward()`

위치:
- `diffsynth/diffsynth/models/wan_video_dit.py:229-245`

현재는:

```python
input_x = modulate(self.norm1(x), shift_msa, scale_msa)
x = self.gate(x, gate_msa, self.self_attn(input_x, freqs))
```

네 목표에 맞는 가장 자연스러운 변경은 예를 들면:

```python
base_sa = self.self_attn(input_x, freqs)
custom_sa = self.custom_self_attn(input_x, freqs)
sa_out = base_sa + self.custom_alpha * custom_sa
x = self.gate(x, gate_msa, sa_out)
```

장점:
- base self-attn을 유지한 채 **병렬 branch** 추가 가능
- `custom_sa`와 `base_sa`의 합/concat/proj/gate를 자유롭게 설계 가능
- 기존 `SelfAttention` 구현을 크게 안 건드려도 됨

### 추천 이유
네 설명이 “**selfattn을 하는 부분에서 병렬분기로 빼서 custom attn을 넣고 싶다**”였기 때문에,
**`DiTBlock.forward()`에서 병렬 합성하는 방식**이 가장 목표에 정확히 맞다.

---

## 7.2 더 아래 seam: `SelfAttention.forward()` 자체 교체

위치:
- `diffsynth/diffsynth/models/wan_video_dit.py:139-162`

현재는:

```python
q = self.norm_q(self.q(x))
k = self.norm_k(self.k(x))
v = self.v(x)
q = rope_apply(q, freqs, self.num_heads)
k = rope_apply(k, freqs, self.num_heads)
x = self.attn(q, k, v)
return self.o(x)
```

여기에 병렬 custom attn을 넣는 방법도 가능하다.

예:

```python
base = self.attn(q, k, v)
custom = self.custom_attn(q, k, v, freqs)
out = base + self.custom_alpha * custom
return self.o(out)
```

장점:
- q/k/v를 직접 활용 가능
- custom branch를 attention primitive 수준에서 설계 가능

단점:
- `enable_usp()`가 `block.self_attn.forward`를 monkey patch한다 (`wan_video.py:89-108`)
- 따라서 **USP / sequence parallel까지 고려하면 호환성 관리가 더 번거롭다**

### 실무 추천
- **처음 구현:** `DiTBlock.forward()`에서 병렬 branch 합성
- **나중 최적화:** 필요하면 `SelfAttention.forward()` 내부로 내려가기

---

## 8. 네 경우 가장 추천되는 구현 방식

## 방식 A: block 수준 병렬 branch

### 개념
- 기존 `self.self_attn(input_x, freqs)` 유지
- 별도의 `self.custom_self_attn(input_x, freqs, maybe context)` 추가
- 둘을 합치거나, concat 후 projection, 혹은 learned gate로 혼합

### 추천 위치
- 파일: `diffsynth/diffsynth/models/wan_video_dit.py`
- 클래스: `DiTBlock`

### 장점
- training/inference 경로 모두 자동 반영
- TI2V 구조를 건드리지 않음
- `first_frame_latents`, `seperated_timestep` 같은 TI2V 특수 로직과 충돌이 적음

---

## 방식 B: SelfAttention wrapper 모듈화

예:
- `SelfAttention` 유지
- 새 `ParallelSelfAttention` 또는 `CustomHybridSelfAttention` 클래스 생성
- `DiTBlock.self_attn`를 이 클래스로 교체

장점:
- block 코드를 덜 건드림
- UCPE류 patching 스타일로 block별 교체하기 쉬움

주의:
- `forward(x, freqs)` 시그니처를 유지하는 편이 안전함
- USP monkey patch 경로와 충돌 가능성 점검 필요

---

## 9. TI2V에서 특히 주의할 점

## 9.1 first frame은 조건 프레임이다

`loss.py:21-29`, `wan_video.py:335-336`

- training/inference 모두 first frame latent가 고정/복원됨
- 네 custom attn이 이 frame token을 어떻게 소비하느냐에 따라
  전체 안정성이 크게 달라질 수 있다.

즉, outpainting/extension 류 실험이라면:
- **first-frame token을 강한 anchor로 유지할지**
- 아니면 custom branch에서 first-frame token을 주변 token으로 broadcast할지

이 설계가 중요하다.

---

## 9.2 `t_mod` shape가 일반 T2V와 다를 수 있다

`wan_video.py:1376-1389`, `wan_video_dit.py:229-239`

TI2V에서는 `seperated_timestep=True` 때문에
`DiTBlock.forward()` 안의 `t_mod`가 sequence-aware case로 들어올 수 있다.

다행히 self-attn 입력인 `input_x` shape는 여전히 token sequence `[B, S, C]` 형태이므로,
네 custom branch가 **`input_x`만 받아서 동작**하면 크게 문제 없다.

즉,
- **`input_x` 기반 custom branch**는 비교적 안전
- **`t_mod` 자체를 직접 쓰는 branch**는 sequence case까지 고려 필요

---

## 9.3 trainable 범위

기본 스크립트는 `--trainable_models "dit"`.

즉 custom branch를
- `DiTBlock` 내부
- `SelfAttention` 내부
- `WanModel` 하위

에 넣으면 기본 full training 대상에 포함된다.

반대로 `pipe` 바깥이나 별도 모듈로 분리하면,
optimizer 대상에 빠지지 않도록 추가 조치가 필요하다.

---

## 10. 추천 수정 포인트 요약

### 1순위 수정 파일
- `diffsynth/diffsynth/models/wan_video_dit.py`

### 직접 손댈 가능성이 큰 클래스
- `SelfAttention`
- `DiTBlock`
- 필요 시 `WanModel` (block 생성부)

### 보조로 확인할 파일
- `diffsynth/diffsynth/pipelines/wan_video.py`
  - TI2V conditioning/fused-latent/timestep 구조
- `diffsynth/examples/wanvideo/model_training/train.py`
  - `input_image`가 어디서 들어오는지
- `diffsynth/diffsynth/diffusion/loss.py`
  - first-frame 제외 loss 구조

---

## 11. 추천 구현 초안 (개념)

### 가장 무난한 첫 버전

```python
class DiTBlock(nn.Module):
    def __init__(...):
        ...
        self.self_attn = SelfAttention(dim, num_heads, eps)
        self.custom_self_attn = MyCustomAttention(dim, num_heads, eps)
        self.custom_alpha = nn.Parameter(torch.tensor(0.0))

    def forward(self, x, context, t_mod, freqs):
        ...
        input_x = modulate(self.norm1(x), shift_msa, scale_msa)

        base_sa = self.self_attn(input_x, freqs)
        custom_sa = self.custom_self_attn(input_x, freqs)
        sa_out = base_sa + self.custom_alpha * custom_sa

        x = self.gate(x, gate_msa, sa_out)
        x = x + self.cross_attn(self.norm3(x), context)
        ...
        return x
```

이 방식은:
- 네 목표와 가장 직접적으로 맞고
- TI2V 학습/추론 구조를 거의 안 깨고
- ablation도 쉽다 (`custom_alpha=0`으로 baseline 복귀 가능)

---

## 12. 한 줄 정리

Wan2.2-TI2V-5B에서 네 custom attention 실험은 **`wan_video_dit.py`의 `DiTBlock.forward()`를 중심으로 self-attn 병렬 branch를 추가하는 방식이 가장 자연스럽다.**

그리고 TI2V의 차별점은 block 구조보다 **`input_image -> first-frame VAE latent fusion` + `separated timestep`**에 있으므로,
custom attn 실험을 하더라도 반드시 `wan_video.py`의 TI2V conditioning 경로를 같이 보고 설계하는 것이 안전하다.
