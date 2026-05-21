# Final Decisions

## 1. 최종 목표

최종 목표는 다음과 같다.

> **OpenVid 계열 비디오와 캡션을 입력으로 받아, Wan2.1-T2V-1.3B 기반 video outpainting 모델을 학습하고, FYC의 layout/geometry 아이디어를 `DiTBlock.self_attn` 병렬분기 `LayoutAttn`으로 이식한다.**

이번 개정에서는 이 목표를 실제 구현 관점에서 다시 고정한다.

---

## 2. backbone 결정

### 결정
**주 백본은 `Wan2.1-T2V-1.3B`로 확정한다.**

### 이유
1. `diffsynth/examples/wanvideo/model_training/train.py` 와 `wan_video.py` 기준으로 볼 때, Wan 2.1 T2V 경로가 가장 단순하고 stock 구조를 덜 비튼다.
2. stock Wan2.1-T2V baseline의 핵심 입력은 `prompt`, `input_video`, `height`, `width`, `num_frames` 이다. 즉 v1 outpaint도 이 단순한 T2V 입력면을 유지한 채, known/unknown 분리 conditioning만 별도 경로로 추가하는 쪽이 가장 자연스럽다.
3. `Wan2.1-T2V-1.3B`는 stock DiffSynth `model_configs.py` 기준으로 `has_image_input=False`, `patch_size=[1,2,2]`, `in_dim=16`, `out_dim=16`, `dim=1536`, `num_heads=12`, `num_layers=30` 를 사용하고, VAE는 `WanVideoVAE(z_dim=16, upsampling_factor=8)` 이다.
4. tokenizer 기본 경로도 stock training 코드 기준 `Wan-AI/Wan2.1-T2V-1.3B`용 UMT5-XXL 이므로, v1 baseline은 **prompt + input_video 기반 T2V 경로** 위에 서는 것이 가장 일관적이다.
5. 지금 계획은 이미 **81 frames + 512×512** 를 유지하므로 token 수가 `21504`로 커진다. 이 조건에서 v1 correctness를 우선하려면 14B보다 1.3B가 훨씬 현실적이다.

## 3. stock T2V를 그대로 쓰지 않는 이유

### 결정
**stock T2V의 condition-less latent input 경로를 그대로 쓰지 않고, outpainting 전용 masked latent conditioning을 별도 경로로 추가한다.**

### 코드 근거
- `wan_video.py::WanVideoUnit_InputVideoEmbedder`
  - `input_video` 전체를 바로 latent로 encode해 model input으로 넘긴다.
- `loss.py::FlowMatchSFTLoss`
  - 기본적으로 full latent noise / full target 기준 loss를 계산한다.

### 이유
이 구조는 일반적인 text-to-video 생성에는 맞지만,
**outpainting처럼 known region은 고정하고 unknown region만 복원해야 하는 문제에는 그대로 맞지 않는다.**

### 대체 결정
- v1은 stock **prompt + input_video** T2V skeleton을 유지한다.
- 대신 stock T2V skeleton 위에 아래 조합을 새로 올린다.
  - `condition_mask_latents * condition_latents + unknown_mask_latents * noisy_target`
  - unknown-region masked `FlowMatchOutpaintLoss`
  - batch-aware `token_timestep_map`

### Wan2.1-T2V에서 이 방법론이 유효한 이유
1. base DiT 입력 채널 수를 바꾸지 않고도 latent composition만으로 known/unknown 역할 분리를 표현할 수 있다.
2. `patch_size=[1,2,2]` 와 16px grid 정렬 규칙 덕분에 token-wise mask/timestep map을 안정적으로 정의할 수 있다.
3. `LayoutAttn`을 self-attn 병렬 branch로 두면 text path를 건드리지 않고 geometry 조건을 추가할 수 있다.
4. `layout_alpha=0` baseline parity 검증이 가능해, outpaint branch가 stock Wan2.1 경로를 얼마나 바꾸는지 통제하기 쉽다.
5. round/tile inference에서도 scheduler는 global하게 유지하고, tile prediction만 step 내부에서 merge하면 Wan latent-video denoising 의미를 보존하기 쉽다.

## 4. FYC에서 가져갈 것과 버릴 것

### 가져갈 것
1. **문제 정의**
   - anchor(source) / target / overlap / unknown region 기반 outpainting formulation
2. **LE(Layout Encoder)**
   - anchor clip을 token bank로 압축해서 denoiser block에 반복 주입하는 개념
3. **RRE(Relative Region Embedding)**
   - `relative_position = [dy, dx, anchor_h, anchor_w, target_h, target_w]`
4. **추론 스케줄링**
   - round-wise canvas growth
   - tile-wise generation
   - Gaussian overlap blending

### 그대로 가져오지 않을 것
1. U-Net 전용 9-channel concat 구조
2. IPCrossAttention 중심의 adapter path
3. SAM 의존 LE
4. FYC 현재 코드의 tile post-step latent merge 방식

### 새로 정의하는 부분
1. Wan latent / token space 기준 mask semantics
2. batch-aware token-wise timestep map
3. DiT self-attn parallel branch `LayoutAttn`
4. `FlowMatchOutpaintLoss`

---

## 5. 데이터 포맷 결정

### 결정
외부 CSV는 아래 alias를 허용한다.

| 역할 | 허용 컬럼 |
| --- | --- |
| 비디오 경로 | `video_path` 또는 `video` |
| 캡션 | `caption` 또는 `prompt` |

### 내부 canonical key
문서와 구현 내부에서는 **`video`, `prompt`** 로 통일한다.

### 이유
- 사용자는 OpenVid CSV를 `video_path/caption` 형태로 준비할 가능성이 높다.
- `diffsynth` 학습 엔트리는 `video`, `prompt` 를 쓰는 편이 자연스럽다.
- 따라서 loader에서 alias를 흡수하는 편이 가장 안전하다.

---

## 6. mask semantics 결정

### 결정
`condition_mask` semantics는 아래로 **고정**한다.

- `condition_mask = 1` → known region
- `condition_mask = 0` → unknown region
- `unknown_mask = 1 - condition_mask`

### 이유
이 규칙이면 아래 두 식이 모두 일관되다.

```python
model_latents = condition_mask * condition_latents + unknown_mask * noisy_target
loss = mse(noise_pred, target) on unknown_mask only
```

이 규칙은 MainPLAN 전체에서 바뀌지 않는다.

---

## 7. spatial / temporal alignment 결정

### 결정
v1에서는 다음 alignment를 강제한다.

1. **clip 길이 = 81 frames**
2. spatial target / tile window size = **512×512**
3. 모든 window 경계 / overlap / canvas size / padding / tile 좌표는 **16 pixel grid** 에 정렬
4. 한 training/inference sample 안에서는 **same geometry over all 81 frames**

### 이유
- `Wan2.1-T2V-1.3B`는 `WanVideoVAE(z_dim=16, upsampling_factor=8)` 를 사용한다.
- `WanModel.patch_size=[1,2,2]`
- 따라서 DiT token 하나는 spatially `8 × 2 = 16` pixel에 대응한다.
- FYC가 사용한 canonical square outpainting window(`512×512`)와 직접 대응되어 task contract를 보존하기 쉽다.
- 경계가 16 grid와 맞지 않으면 token-wise known/unknown timestep 분리가 애매해진다.

---

## 8. anchor(source) 정의 결정

### 결정
`anchor_video`는 항상 **current known source window 전체**를 뜻한다.

- training: raw clip에서 샘플링한 source window
- inference round 0: 입력 source video 전체
- inference round n>0: previous round output canvas 전체

### 중요한 결과
- tile마다 LE를 새로 돌리지 않는다.
- **한 round 안에서는 같은 anchor에서 layout tokens를 1회 생성하고 재사용**한다.
- tile별 차이는 `relative_position`과 `condition_video/mask`가 만든다.

이 규칙은 FYC의 round-wise anchor 재사용과 맞고, 계산량도 안정적이다.

---

## 9. LayoutAttn 설계 결정

### 결정
`LayoutAttn`은 separate module로 만들고,
**`DiTBlock.forward()`의 self-attn residual에만 병렬 branch로 삽입**한다.

개념적으로:

```python
input_x = modulate(self.norm1(x), shift_msa, scale_msa)
base_sa = self.self_attn(input_x, freqs)
layout_sa = self.layout_attn(input_x, layout_dit_input)
residual = base_sa + alpha * layout_sa
x = self.gate(x, gate_msa, residual)
```

### 유지 규칙
- text cross-attn branch는 건드리지 않는다.
- patchify 이전 conv hint 방식으로 바꾸지 않는다.
- LayoutAttn은 self-attn을 **대체**하지 않고 **병렬 보강**만 한다.

---

## 10. LE(Layout Encoder) v1 결정

### 결정
**v1 LE는 SAM이 아니라 Wan VAE latent 기반 encoder로 간다.**

### 추가 고정점
- `anchor_video`는 LE 직전에 **fixed encoder size**로 resize 한다.
- v1 default `anchor_encoder_size = 512×512`
- 실제 anchor의 원래 크기 정보는 `relative_position`이 보존한다.

### 이유
1. batch collation이 쉬워진다.
2. Wan latent-space backbone과 자연스럽게 맞는다.
3. source window가 round마다 달라져도 LE 입력 shape를 고정할 수 있다.

---

## 11. RRE 표현 결정

### 결정
RRE는 FYC의 6D tuple을 그대로 유지한다.

```text
[dy, dx, anchor_h, anchor_w, target_h, target_w]
```

### 추가 고정점
- 값은 **working-space raw 좌표가 아니라, target-local pixel 좌표계**에서 계산한다.
- training에서 target crop을 512×512로 resize 했다면, `dy/dx/anchor_h/anchor_w`도 그 resize가 반영된 값이어야 한다.
- inference tile에서도 동일하게, `target_h/target_w`는 tile-local target size다.

---

## 12. loss와 merge 위치 결정

### 결정 1
loss는 stock `FlowMatchSFTLoss`를 그대로 쓰지 않고,
**unknown-region masked `FlowMatchOutpaintLoss`** 로 분기한다.

### 결정 2
FYC tiled inference의 핵심 아이디어는 유지하지만,
Wan v1에서는 **tile별 scheduler.step 결과를 합치는 방식이 아니라, tile별 model prediction을 step 안에서 merge한 뒤 global scheduler.step** 을 한다.

### 이유
- global `known-region reclamp`
- token-wise timestep contract
- tile 간 일관된 scheduler state
를 유지하기 쉽다.

---

## 13. 비채택 대안

| 대안 | 비채택 이유 |
| --- | --- |
| FYC 전체 U-Net 구조 재현 | Wan DiT 목표와 멀어지고 유지보수 비용이 커짐 |
| stock T2V latent-only path 유지 | known/unknown 분리 conditioning을 넣을 seam이 부족함 |
| stock `input_video`만으로 known/unknown conditioning을 대신하려는 시도 | overlap/unknown 분리와 geometry 제어를 직접 표현할 수 없음 |
| SAM 기반 LE를 v1부터 사용 | 비용/의존성/실패 요인 과다 |
| LayoutAttn을 text cross-attn에 섞기 | 역할 분리가 흐려져 해석이 어려움 |
| tile post-step latent merge 유지 | global timestep/mask contract 관리가 어려움 |
| `UnifiedDataset.default_video_operator()` 그대로 사용 | temporal random start와 geometry-aware sample build 요구를 충족 못함 |

---

## 14. 이 문서에서 확정한 비가역 전제

1. **Wan2.1-T2V-1.3B skeleton 유지**
2. **stock T2V latent-only path 대신 masked latent conditioning 채택**
3. **LayoutAttn = separate module + self-attn parallel branch**
4. **LE v1 = VAE latent encoder**
5. **RRE = FYC 6D 유지**
6. **CSV alias 허용 + 내부 canonical key 통일**
7. **known=1 mask semantics 고정**
8. **16px spatial grid alignment 강제**
9. **round anchor 재사용 + tile별 relative_position 분기**
10. **per-step prediction merge + global scheduler step**

이 10개는 MainPLAN 전체의 고정 전제다.
