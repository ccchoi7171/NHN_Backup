# Wan/diffsynth에서 LayoutAttn을 꽂을 정확한 지점

## 1. 이 문서의 목적

이 문서는 **FYC를 Wan으로 “대충 연결”하기 위한 브리지 문서가 아니다.**

목표는 더 직접적이다:

> **Wan/diffsynth의 실제 DiT 구현에서, FYC의 layout conditioning을 어디에 어떤 형태로 이식해야 하는가?**

특히 네가 원하는 방향인

- **Wan2.1 / Wan2.2 계열 DiT**
- **self-attention seam에 병렬 LayoutAttn branch**
- **UCPE는 아이디어만 참고하고 백본/의존 구조로 삼지 않음**

을 기준으로, **정확한 파일 / 클래스 / 함수 지점**을 지정한다.


---

## 2. 먼저 결론

가장 중요한 결론부터 적으면:

### 핵심 삽입 지점 1순위
- `diffsynth/diffsynth/models/wan_video_dit.py`
  - `class DiTBlock`
  - `def forward(self, x, context, t_mod, freqs)`

여기가 **LayoutAttn을 병렬 branch로 넣어야 하는 가장 정확한 seam**이다.

### 핵심 삽입 지점 2순위
- `diffsynth/diffsynth/pipelines/wan_video.py`
  - `def model_fn_wan_video(...)`

여기가 **외부에서 만든 layout condition dict를 DiT block까지 운반하는 중앙 통로**다.

### 핵심 삽입 지점 3순위
- `diffsynth/diffsynth/pipelines/wan_video.py`
  - `WanVideoPipeline.units`
  - 새 `PipelineUnit`

여기가 **FYC식 layout input(LE output, RRE, mask/meta 등)을 생성해서 shared input으로 넣는 시작점**이다.


---

## 3. 왜 이 seam이 정확한가

FYC에서 보존해야 할 핵심은 “layout condition이 따로 존재하고, 그 정보가 반복적으로 denoiser block에 들어간다”는 점이다.

Wan/diffsynth에서 그와 가장 자연스럽게 대응되는 지점은 다음 순서다.

1. **pipeline unit이 외부 조건을 만든다**
2. **`model_fn_wan_video`가 그 조건을 block loop로 전달한다**
3. **각 `DiTBlock`이 self-attention residual 계산 시 병렬 LayoutAttn branch를 합친다**

즉,

> layout condition은 pipeline 밖에서 임시로 붙는 보조 입력이 아니라,  
> **DiT block의 resident branch**가 되어야 한다.

이 관점이 “bridge”가 아니라 “이식”에 가깝다.


---

## 4. Wan2.2 T2V와 TI2V가 왜 같은 block seam을 공유하는가

### 4-1. 공통 backbone

`diffsynth/diffsynth/configs/model_configs.py`를 보면:

- `Wan-AI/Wan2.2-T2V-A14B`
- `Wan-AI/Wan2.2-I2V-A14B`
- `Wan-AI/Wan2.2-TI2V-5B`

모두 결국 **`diffsynth.models.wan_video_dit.WanModel`**을 사용한다.

즉, 모델 family가 달라도 transformer block의 본체는 동일 계열이다.

### 4-2. 실제 block 클래스도 동일

`WanModel.__init__`:

- `self.blocks = nn.ModuleList([DiTBlock(...) for _ in range(num_layers)])`

즉 T2V/TI2V 모두 **동일한 `DiTBlock` 반복 구조**를 쓴다.

### 4-3. 차이는 upstream input 경로

둘의 차이는 **block 내부가 아니라 block에 들어가기 전 준비 단계**에 있다.

#### Wan2.2-T2V-A14B
- `has_image_input=False`
- `in_dim=16`
- 순수 latent + text context 중심

#### Wan2.2-TI2V-5B
- `has_image_input=False`
- `in_dim=48`
- `seperated_timestep=True`
- `require_clip_embedding=False`
- `require_vae_embedding=False`
- `fuse_vae_embedding_in_latents=True`

즉 TI2V는 input image를 **`y`나 clip token으로 넣는 게 아니라**,  
**VAE latent를 직접 `latents` 안에 fuse**해서 block으로 보낸다.

하지만 그 이후에는 둘 다 결국:

- `x`
- `context`
- `t_mod`
- `freqs`

를 만들어서 **같은 `for block in dit.blocks:` loop**를 돈다.

따라서:

> **LayoutAttn을 block seam에 꽂으면 T2V와 TI2V 모두 같은 지점을 공유한다.**


---

## 5. 정확히 어떤 함수들을 수정해야 하나

## 5-1. `diffsynth/diffsynth/models/wan_video_dit.py::DiTBlock.__init__`

현재 `DiTBlock`은 대략 이런 구성이다.

- `self.self_attn`
- `self.cross_attn`
- `self.ffn`
- `self.norm1 / norm2 / norm3`
- `self.modulation`
- `self.gate`

여기에 새로 들어가야 할 것은:

- `self.layout_attn`
- 필요하면 `self.layout_norm`
- 필요하면 `self.layout_gate` 또는 `self.layout_proj`

### 왜 여기서 만들어야 하나

LayoutAttn이 block-resident module이어야:

- 모든 block이 동일한 구조를 갖고
- trainable parameter scope가 명확하고
- LoRA/full finetune 대상도 block 단위로 제어하기 쉽다.

### 추천 형태

가장 깔끔한 형태는 `wan_video_dit.py` 안에 억지로 길게 넣는 것보다,

- 새 파일: `diffsynth/diffsynth/models/wan_video_layout_attn.py`

를 만들고,

- `DiTBlock.__init__`에서 import해서 붙이는 방식이다.

이유:

- `wan_video_dit.py`는 이미 Wan 변형들이 많이 섞여 있다.
- layout branch를 별도 모듈로 분리해야 나중에 Wan2.2 / Wan2.1 / 다른 variant에 재사용하기 쉽다.


---

## 5-2. `diffsynth/diffsynth/models/wan_video_dit.py::DiTBlock.forward`

현재 핵심 흐름은:

1. `input_x = modulate(self.norm1(x), shift_msa, scale_msa)`
2. `self.self_attn(input_x, freqs)`로 self-attn residual 계산
3. gate 적용
4. `cross_attn(self.norm3(x), context)`
5. MLP

여기서 **정확한 삽입 위치**는 다음이다.

### 가장 추천하는 위치

`self.self_attn(input_x, freqs)`의 residual을 만든 **직후 혹은 병렬 계산 후 합치는 위치**

즉 개념적으로는:

```python
input_x = modulate(self.norm1(x), shift_msa, scale_msa)

self_residual = self.self_attn(input_x, freqs)
layout_residual = self.layout_attn(input_x, layout_dit_input)  # 새 branch
residual = self_residual + layout_residual

x = self.gate(x, gate_msa, residual)
```

### 왜 여기인가

이 지점은:

- self-attention이 token 간 internal mixing을 수행하는 자리이고
- 네가 생각한 “selfAttention에 병렬 분기하여 LayoutAttn 삽입”과 정확히 대응된다.

반대로 아래는 덜 적합하다:

- `cross_attn`에 섞기  
  → text와 layout이 한 branch에서 섞여 역할이 흐려짐
- patchify 이전 conv/adapter로 넣기  
  → FYC의 LE/RRE처럼 **attention-readable token condition**이 아니라 conv hint로 바뀜
- head 직전만 수정하기  
  → 모든 block에서 누적되어야 할 layout guidance 효과가 약해짐


---

## 5-3. `diffsynth/diffsynth/models/wan_video_dit.py::WanModel.__init__`

`WanModel.__init__`는 block stack을 생성하는 곳이다.

여기서 해야 하는 일은:

1. `DiTBlock`이 `layout_attn`을 가질 수 있게 constructor를 넓히거나
2. block 생성 직후 반복문으로 각 block에 layout branch를 부착하거나
3. layout branch 설정값(layer selection, dim, heads, token dim 등)을 model-level config로 저장

### 추천

`DiTBlock` 생성자에 layout 관련 옵션을 직접 넘기는 방법이 제일 정직하다.

예:

- `use_layout_attn`
- `layout_token_dim`
- `layout_num_heads`
- `layout_inject_layers`

다만 **모든 block에 생성하고 실제 사용 layer만 forward에서 켜는 방식**이 구현 단순성은 더 높다.


---

## 5-4. `diffsynth/diffsynth/models/wan_video_dit.py::WanModel.forward`

현재 repo에서 실제 추론의 메인 경로는 `model_fn_wan_video`지만,
`WanModel.forward`도 **직접 호출 경로 / 구조적 정합성** 때문에 같이 맞춰주는 편이 안전하다.

즉:

- `DiTBlock.forward(..., layout_dit_input=None)`로 바꾸면
- `WanModel.forward` 내부 block loop도 그 arg를 넘길 수 있어야 한다.

이걸 안 맞추면 나중에:

- direct model call
- export
- 디버깅
- 다른 training harness

에서 interface mismatch가 생길 수 있다.


---

## 5-5. `diffsynth/diffsynth/pipelines/wan_video.py::model_fn_wan_video`

이 함수는 사실상 **Wan inference/training의 중앙 DiT 호출 어댑터**다.

현재도 여기에:

- `context`
- `clip_feature`
- `y`
- `reference_latents`
- `vace_context`
- `control_camera_latents_input`

같은 외부 조건이 모인다.

따라서 새 layout branch를 위한 **정확한 운반 지점**도 여기다.

### 이 함수에서 해야 할 일

1. 시그니처에 새 인자 추가
   - 예: `layout_dit_input=None`
2. block loop의 `gradient_checkpoint_forward(...)` 호출에 `layout_dit_input=...` 전달
3. non-checkpoint / checkpoint / offload 경로가 모두 같은 arg를 받도록 유지

중요한 점:

`gradient_checkpoint_forward`는 이미 `**kwargs`를 지원한다.  
즉 `layout_dit_input=...`를 넘기는 구조 자체는 현재 유틸과 충돌하지 않는다.

이건 `diffsynth/diffsynth/core/gradient/gradient_checkpoint.py`에서 확인된다.


---

## 5-6. `diffsynth/diffsynth/pipelines/wan_video.py::WanVideoPipeline.units`

FYC에서 LE/RRE 입력은 자동으로 만들어졌듯,
Wan 쪽에서도 **layout condition을 만드는 전용 `PipelineUnit`**가 필요하다.

이 문서 기준 추천은:

- 새 unit 추가:
  - 예: `WanVideoUnit_LayoutCondition`

그리고 `WanVideoPipeline.units` 안에 적절한 순서로 배치한다.

### 추천 위치

대체로 아래 근처가 가장 자연스럽다.

- `WanVideoUnit_PromptEmbedder()`
- `WanVideoUnit_InputVideoEmbedder()`
- `WanVideoUnit_ImageEmbedderVAE()`
- `WanVideoUnit_ImageEmbedderCLIP()`
- `WanVideoUnit_ImageEmbedderFused()`

이 주변은 “denoiser에 들어가기 전 외부 조건을 만드는 구역”이다.

### 이 unit의 역할

이 unit은 FYC의 구조를 받아 다음과 같은 dict를 만들어야 한다.

예:

```python
layout_dit_input = {
    "layout_tokens": ...,
    "layout_mask": ...,
    "relative_position": ...,
    "anchor_meta": ...,
}
```

중요한 것은:

> `layout_dit_input`은 `clip_feature`, `y`, `context`에 억지로 흡수되지 않고  
> **독립된 first-class input dict**로 유지되어야 한다.


---

## 5-7. `diffsynth/diffsynth/pipelines/wan_video.py::WanVideoUnit_CfgMerger.process`

이 함수는 매우 중요하다.

현재 `cfg_merge=True`일 때 concat하는 텐서 이름은:

- `context`
- `clip_feature`
- `y`
- `reference_latents`

뿐이다.

즉 새로 `layout_dit_input` dict를 추가하면,
**그냥 둬서는 CFG merge 배치 확장에서 빠진다.**

### 왜 문제인가

positive / negative branch를 합쳐서 batch dim을 늘리는 경우,
layout input도 같은 방식으로 batch 확장되어야 한다.

그런데 현재는 dict를 자동 concat하지 않는다.

### 따라서 필요한 수정

`layout_dit_input` 전용 merge 로직을 추가해야 한다.

예:

- 텐서 필드는 batch dim concat
- 스칼라/메타 필드는 복제
- `None`은 그대로 유지

이 부분을 놓치면 inference에서 가장 먼저 shape mismatch나 batch mismatch가 난다.


---

## 6. T2V / TI2V / I2V에서 upstream 입력 경로는 어떻게 다른가

## 6-1. T2V

예시:
- `diffsynth/examples/wanvideo/model_inference/Wan2.2-T2V-A14B.py`

흐름:

- prompt → `context`
- noise init → `latents`
- 이후 `model_fn_wan_video`로 들어감

즉 T2V는 가장 단순하다.

## 6-2. TI2V

예시:
- `diffsynth/examples/wanvideo/model_inference/Wan2.2-TI2V-5B.py`

핵심 차이:

- `WanVideoUnit_ImageEmbedderFused.process`
- input image를 VAE latent로 바꾼 뒤
- `latents[:, :, 0:1] = z`
- `fuse_vae_embedding_in_latents=True`

즉 TI2V는 first-frame latent를 **직접 latent tensor 내부에 fuse**한다.

그리고 `model_fn_wan_video`에서는

- `dit.seperated_timestep`
- `fuse_vae_embedding_in_latents`

분기를 타서 timestep 처리까지 달라진다.

하지만 block seam은 여전히 동일하다.

## 6-3. I2V / Fun-InP 계열

이쪽은 `y` 또는 reference/control 계열 입력 경로가 더 많이 보인다.

예:

- `WanVideoUnit_ImageEmbedderVAE`
- `WanVideoUnit_FunReference`
- `WanVideoUnit_FunControl`

즉 outpainting 관점에서 보면:

- **TI2V는 latent-fusion형**
- **I2V/Fun-InP는 보조 conditioning channel형**

으로 볼 수 있다.


---

## 7. “정확한 이식” 관점에서 무엇을 재사용하면 안 되는가

## 7-1. `clip_feature`를 LE 대체로 쓰면 안 된다

이건 CLIP image token 경로다.

FYC의 LE는:

- anchor video 기반
- dense layout feature를
- 별도 token bank로 만들고
- RRE와 결합한다.

이걸 `clip_feature` 하나로 대체하면 정보량과 역할이 달라진다.

## 7-2. `y`를 layout token 대체로 쓰면 안 된다

`y`는 VAE latent/image hint 경로다.

이건 pixel/latent conditioning이지
**attention-readable layout token stream**이 아니다.

## 7-3. `control_camera_latents_input` 경로를 그대로 복사하면 안 된다

이건 patchify 단계의 adapter/control path다.

네가 원하는 건 camera control이 아니라
**layout relation을 읽는 dedicated attention branch**다.

즉 UCPE에서 배워야 할 것은:

- block seam에 병렬 분기 넣는 패턴
- pipeline에서 external dict를 넘기는 패턴

이지,
camera-specific module 구조 자체가 아니다.


---

## 8. FYC를 가장 보존하려면 어떤 contract를 유지해야 하나

네가 self-attn parallel LayoutAttn으로 가더라도,
아래 3개 contract는 유지하는 편이 좋다.

### contract 1. text와 layout을 분리할 것

FYC는 text와 layout을 완전히 같은 조건으로 취급하지 않는다.

Wan에서도:

- text는 기존 `context`
- layout은 새 `layout_dit_input`

처럼 분리해야 한다.

### contract 2. RRE는 layout branch 쪽으로 들어갈 것

FYC에서 relative position은 layout token branch와 강하게 결합된다.

따라서 Wan에서도 RRE는:

- text embedding에 섞기보다
- layout token 생성 또는 layout attn 입력 구성 단계에서 반영

하는 편이 더 가깝다.

### contract 3. 모든 denoising block이 layout을 반복 참조할 것

FYC의 conditioning은 한 번만 쓰는 힌트가 아니라,
denoising 전 과정에서 반복 참조되는 구조다.

따라서:

- encoder front에 한 번 넣고 끝내는 것보다
- block-level branch로 매 층에서 참조하는 것이 낫다.


---

## 9. 추천 구현 구조

가장 권하는 구조는 아래다.

### 새 파일
- `diffsynth/diffsynth/models/wan_video_layout_attn.py`
  - `LayoutAttention`
  - 필요하면 `RelativeRegionEmbeddingProjector`
  - 필요하면 `LayoutTokenProjector`

### 수정 파일 1
- `diffsynth/diffsynth/models/wan_video_dit.py`
  - `DiTBlock.__init__`
  - `DiTBlock.forward`
  - `WanModel.__init__`
  - `WanModel.forward`

### 수정 파일 2
- `diffsynth/diffsynth/pipelines/wan_video.py`
  - `WanVideoPipeline.units`
  - 새 `WanVideoUnit_LayoutCondition`
  - `WanVideoUnit_CfgMerger.process`
  - `model_fn_wan_video`

### 필요시 설정 경로
- `diffsynth/diffsynth/configs/model_configs.py`
  - Wan2.2 T2V / TI2V variant에서 layout-attn 사용 여부를 실험적으로 구분하고 싶을 때


---

## 10. 실제 수정 우선순위

### 1단계
- `DiTBlock.forward`에 병렬 LayoutAttn branch 추가

### 2단계
- `model_fn_wan_video`에 `layout_dit_input` 전달 경로 추가

### 3단계
- `WanVideoUnit_LayoutCondition` 추가

### 4단계
- `CfgMerger`가 새 dict를 batch 확장하도록 수정

### 5단계
- `WanModel.forward` interface 정합성 맞추기

이 순서가 좋은 이유는:

- 먼저 block seam을 고정하고
- 그 다음 data transport를 붙이고
- 마지막에 pipeline generation을 붙이는 순서이기 때문이다.


---

## 11. 최종 판단

네가 원하는 “정확한 insertion point”는 결국 하나로 요약된다.

> **Wan/diffsynth에서 LayoutAttn을 꽂을 핵심 seam은 `DiTBlock.forward`의 self-attention residual 경로다.**

그리고 그 branch를 실제로 살아 있게 만들려면 반드시 같이 잡아야 하는 운반 경로는:

> **`model_fn_wan_video` + `WanVideoPipeline.units` + `WanVideoUnit_CfgMerger`**

이다.

즉 구조적으로는:

- **block seam**: `wan_video_dit.py`
- **condition transport seam**: `wan_video.py::model_fn_wan_video`
- **condition generation seam**: `wan_video.py::PipelineUnit`

이 세 축이 같이 수정되어야 한다.

이 중 하나만 바꾸면 “이식”이 아니라 다시 임시 결합이 된다.
