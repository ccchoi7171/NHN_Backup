# Ralplan Prompt: Wan2.1 CAA Implementation

아래 요구사항을 기준으로 repo를 분석하고 구현 계획을 세운 뒤, 최소한의 코드 변경으로 구현하라.

## 1. Repo

```text
/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/diffsynth
```

기존 구현에는 self-attn과 layout-attn이 병렬로 들어간 코드가 있을 수 있으므로 참고하되, 이번 구조는 그것과 다르다.

이번 구조는 다음 순서이다.

```text
LayerNorm / AdaLN
→ Self-Attn                 frozen
→ LayerNorm
→ Anchor-Attn / Global-LF-Attn parallel   trainable
→ Text Cross-Attn           frozen
→ FFN                       frozen
```

## 2. Backbone

v1에서는 Wan2.1을 main high-res tile backbone으로 사용한다.

Do:

```text
- Wan2.1 DiT backbone 사용
- VACE는 추론 시 low-res global prior 생성기로만 사용
```

Do not:

```text
- VACE를 학습 backbone으로 사용하지 말 것
- VACE internal context adapter를 수정하지 말 것
- LoRA를 넣지 말 것
```

## 3. Frozen / Trainable

Frozen:

```text
- Wan2.1 Self-Attn
- Wan2.1 Text Cross-Attn
- Wan2.1 FFN
- Wan VAE
- Text encoder
- 기존 timestep/AdaLN 계열
```

Trainable:

```text
- Anchor-Attn Q/K/V/O
- Global-LF-Attn Q/K/V/O
- relative position bias
- anchor/global token projection
- gate γ_anchor, γ_lf
- zero projection
- optional new Norm_CA
```

## 4. CAA 구조

Self-Attn 이후 target hidden token을 받아 CAA를 수행한다.

```text
h = h + SelfAttn_frozen(Norm(h))

u = Norm_CA(h)

h_anchor = AnchorAttn(Q=u, K,V=anchor_tokens, bias=target-anchor position)
h_lf     = GlobalLFAttn(Q=u, K,V=global_lf_tokens, bias=target-global position)

h = h + ZeroProj(γ_anchor · h_anchor + γ_lf · h_lf)

h = h + TextCrossAttn_frozen(Norm(h), text_tokens)
h = h + FFN_frozen(Norm(h))
```

Global-LF와 Anchor는 sequential이 아니라 parallel이다.

## 5. Global-LF-Attn

```text
Q = target hidden token
K = global_lf_token + global_abs_pos_emb + type_emb
V = global_lf_token content
```

Global LF는 dense 1920×1088 canvas에서 온다. 단, strong low-pass가 적용되어야 한다.

Global LF branch는 pseudo-GT reconstruction branch가 아니다. Low-confidence guide로 사용한다.

금지:

```text
- LF와 target GT 사이 direct reconstruction loss
- LF를 target에 직접 복사하도록 유도하는 구조
```

## 6. Anchor-Attn

```text
Q = target hidden token
K = anchor_token + anchor_pos_emb + target_anchor_rel_emb + type_emb
V = anchor_token content
```

SAM 사용 금지. anchor는 Wan VAE latent 기반 구조정보로 만든다.

## 7. Training input

Target main input은 기존 구현과 동일한 3가지이다.

```text
1. target GT latent에 noise 추가
2. target 영역에서 known 부분만 clean하게 유지한 masked target latent
3. known/unknown binary mask
```

이 input은 DiT main stream으로 들어간다. attention Q는 이 input 자체가 아니라 DiT block 내부 hidden token이다.

## 8. Sampling

```text
anchor:
  width  = random [512, 1080]
  height = random [512, 1080]

target:
  size = 512×512
  direction = left/right/top/bottom 중 하나
  target-anchor overlap >= 128px
```

각 direction이 고르게 sampling되도록 sampler에 balancing을 넣는다.

## 9. Global LF 생성

Training:

```text
GT 1920×1080/1088
→ virtual 832×480
→ 1920×1088 projection
→ strong low-pass
→ dense 1920×1088 global LF
```

Inference:

```text
VACE 480×832 output
→ 1920×1088 projection
→ same strong low-pass
→ dense 1920×1088 global LF
```

LF mode 후보:

```text
resize_only
gaussian_sigma20
gaussian_sigma40
downup_240x136
downup_120x68
downup_60x34
```

## 10. Inference

Inference는 두 단계이다.

```text
1. VACE first-stage:
   input 512×512 source
   → 227×227 정도로 480×832 VACE canvas에 배치
   → text prompt 사용
   → 480×832 outpainting 생성

2. CAA high-res generation:
   VACE output → global LF 1920×1088
   source anchor → Wan VAE anchor tokens
   spatial window denoising
   overlap gaussian merge per denoise step
```

Round-based inference:

```text
round1:
  original source as anchor

round2:
  round1 output as anchor

roundk:
  previous round output as anchor
```

Overlap:

```text
target-anchor overlap >= 128px
spatial-window overlap >= 128px
```

## 11. Required scripts

최종 제공:

```text
examples/wanvideo_outpaint_caa/train.py
examples/wanvideo_outpaint_caa/infer.py
```

LF preprocessing scripts:

```text
scripts/make_lf_train_sample.sh
scripts/make_lf_vace_output.sh
```

## 12. WandB / Resume

train.py는 다음을 지원해야 한다.

```text
- wandb logging
- project name / run name 설정
- resume checkpoint
- save interval
- validation
```

## 13. Hardware

```text
B200 8 GPUs
batch_per_gpu = 8
```

smoke test는 더 작은 batch로 먼저 수행 가능하다.

## 14. Code quality

임시 smoke/test 코드는 최종적으로 제거한다.

```text
- 기능별 파일 분리
- hard-coded path 최소화
- CLI로 모든 핵심 옵션 제어
- shape assertion 추가
- 원본 Wan 구조를 불필요하게 수정하지 않음
- 공개 가능한 수준의 코드 정리
```
