# Wan2.1 CAA High-Resolution Video Outpainting Master Plan

## 1. 최종 방향

본 v1 구현은 Wan2.1을 main high-resolution spatial-window backbone으로 사용한다. Wan2.1-VACE는 학습 backbone으로 쓰지 않고, 추론 시 low-resolution global prior 생성기로만 사용한다.

```text
Inference:
512×512 input source video
→ Wan2.1-VACE로 480×832 low-res outpainting
→ 1920×1088 dense low-frequency global canvas 생성
→ Wan2.1 + CAA로 1920×1088 high-res spatial-window generation
→ tile merge
→ final output
```

VACE output은 최종 결과물이 아니다. VACE output은 전체 장면의 coarse semantic/layout prior이며, Global-LF-Attn이 참고할 전역 저주파 canvas를 만들기 위한 입력이다.

## 2. 핵심 철학

Global canvas는 pseudo-GT처럼 작동하면 안 된다. Global-LF branch는 target을 복원하는 정답지 branch가 아니라, 자연스럽게 전역 정보를 제공하는 low-confidence visual guide branch여야 한다.

따라서 다음 원칙을 지킨다.

```text
- Global LF는 dense 1920×1088 coordinate system을 유지한다.
- 하지만 strong low-pass로 high-frequency detail을 제거한다.
- Global-LF branch gate γ_lf는 anchor보다 낮게 시작한다.
- Global LF dropout / corruption / confidence scaling을 지원한다.
- Global LF와 target GT 사이의 직접 reconstruction loss는 사용하지 않는다.
- Target DiT가 LF를 복사하는 방향으로 학습되지 않게 한다.
```

## 3. Backbone 선택

### Wan2.1 기반으로 가는 이유

```text
1. 구조 통제력이 높다.
2. 기존 DiffSynth 기반 LayoutAttn 구현 자산을 재사용할 수 있다.
3. CAA 효과를 명확하게 검증할 수 있다.
4. VACE 내부 Context Adapter / vace_layers와 충돌하지 않는다.
5. VACE는 추론 때 low-frequency global prior generator로만 사용하면 된다.
```

### VACE backbone을 v1에서 쓰지 않는 이유

```text
1. VACE 구조가 Wan DiT + Context Adapter 형태로 복잡하다.
2. VACE context injection과 Anchor-Attn 역할이 겹칠 수 있다.
3. VACE 내부를 수정하면 full fine-tuning에 가까운 부담이 생길 수 있다.
4. 본 연구의 핵심 구조 검증에는 Wan2.1 기반이 더 명확하다.
```

## 4. 학습 input

학습 input은 기존 구현에서 사용했던 target 중심 input 구조를 유지한다.

```text
Target DiT main input:
1. target GT latent에 noise를 입힌 noisy target latent
2. target 영역에서 anchor/known으로 보이는 부분만 clean하게 유지한 masked target latent
3. target 영역의 known / unknown binary mask
```

이 input 자체가 Q는 아니다. DiT patch/token embedding 이후 생성된 hidden token이 Self-Attn, Anchor-Attn, Global-LF-Attn의 query로 사용된다.

## 5. CAA 구조 요약

기존 Wan2.1 block:

```text
LayerNorm / AdaLN
→ Self-Attn
→ Text Cross-Attn
→ FFN
```

Ours:

```text
LayerNorm / AdaLN
→ Self-Attn                          frozen
→ LayerNorm
→ Anchor-Attn / Global-LF-Attn       trainable, parallel
→ Text Cross-Attn                    frozen
→ FFN                                frozen
```

수식 형태:

```text
h = h + SelfAttn_frozen(Norm1(h))

u = Norm_CA(h)

h_anchor = AnchorAttn_trainable(Q=u, K,V=anchor_tokens, bias=target-anchor relation)
h_lf     = GlobalLFAttn_trainable(Q=u, K,V=global_lf_tokens, bias=target-global relation)

h = h + ZeroProj(γ_anchor · h_anchor + γ_lf · h_lf)

h = h + TextCrossAttn_frozen(Norm_Text(h), text_tokens)
h = h + FFN_frozen(Norm_FFN(h))
```

## 6. Frozen / Trainable

Frozen:

```text
- Wan2.1 Self-Attn
- Wan2.1 Text Cross-Attn
- Wan2.1 FFN
- Wan VAE
- Text encoder
- 기존 timestep embedding
- 기존 AdaLN / modulation 계열
```

Trainable:

```text
- Anchor-Attn Q/K/V/O
- Global-LF-Attn Q/K/V/O
- relative / absolute position bias modules
- anchor token projection / resampler
- global LF token projection / encoder
- γ_anchor, γ_lf gates
- Zero projection / output projection
- optional new Norm_CA
```

LoRA는 v1에서 사용하지 않는다. Adapter-only training으로 간다.

## 7. Dataset

```text
Train folder:
/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/dataset/train

Validation folder:
/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/dataset/validation

Test folder:
/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/dataset/test

Train CSV:
/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/dataset/train.csv

Validation CSV:
/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/dataset/validation.csv

Test CSV:
/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/dataset/test.csv
```

모든 영상은 1080×1920 해상도 video-caption pair라고 가정한다. 내부 학습 좌표계는 1920×1088로 맞춘다.

## 8. Hardware

```text
B200 GPU 8장
per-GPU batch = 8 기본값
```

smoke test에서는 더 작은 batch를 허용한다.

## 9. Repo 참고

기존 구조는 다음 repo를 참고한다.

```text
/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/diffsynth
```

주의:

```text
- 기존 repo의 self-attn + layout-attn 병렬 구조를 그대로 따르지 말 것.
- 이번 구조는 self-attn 이후 Anchor-Attn / Global-LF-Attn parallel stage를 삽입한다.
- SAM encoder는 사용하지 않는다.
- anchor 구조 정보는 Wan VAE latent 기반으로 추출한다.
- VACE backbone은 학습 backbone으로 사용하지 않는다.
- VACE는 추론 시 low-res global prior 생성용으로만 사용한다.
```
