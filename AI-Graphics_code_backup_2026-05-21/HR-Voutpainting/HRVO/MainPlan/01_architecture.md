# 01 Architecture

## 목적
이 문서는 Ralph가 가장 먼저 읽어야 하는 **read-first invariant authority**이다. 구현 중 판단이 흔들리면 이 문서를 우선 기준으로 삼고, `diffsynth/`와 `FYC/`는 참고만 한다.

## 최종 시스템 한 줄 요약
`512×512 source video → Wan2.1-VACE low-res prior(480×832) → 1920×1088 Global LF canvas → Wan2.1 + CAA high-res tiled generation → merge`

## 절대 바뀌면 안 되는 결정
1. **Backbone 분리 고정**
   - `Wan2.1` = 학습/추론의 main high-resolution tile backbone
   - `Wan2.1-VACE` = **추론 시에만** low-resolution global prior generator
   - VACE를 training backbone으로 쓰지 않는다.
2. **CAA 삽입 위치 고정**
   - CAA는 기존 Wan DiT block **내부**에 들어간다.
   - 위치: `frozen Self-Attn 직후` / `frozen Text Cross-Attn 직전`
   - 별도의 transformer block을 block 사이에 추가하는 방식이 아니다.
3. **Anchor-Attn / Global-LF-Attn 관계 고정**
   - 두 branch는 **parallel**이다.
   - 둘 다 동일한 post-self-attn hidden을 query로 사용한다.
   - 기본 구조에서 `Anchor → LF` 또는 `LF → Anchor` sequential path를 쓰지 않는다.
4. **Frozen / Trainable 경계 고정**
   - Frozen: Wan Self-Attn, Text Cross-Attn, FFN, Wan VAE, text encoder, timestep/AdaLN 계열
   - Trainable: Anchor-Attn, Global-LF-Attn, token projection/resampler, position bias, gate, zero projection, optional `Norm_CA`
   - v1에서는 **LoRA 금지**
5. **Legacy path 금지**
   - SAM / QFormer / layout_encoder / rre_encoder / old LayoutAttn path를 다시 가져오지 않는다.
   - Anchor 구조 정보는 `Wan VAE latent 기반`으로만 처리한다.
6. **Global LF 역할 고정**
   - Global LF는 pseudo-GT가 아니라 **low-confidence visual guide**이다.
   - direct LF reconstruction loss를 쓰지 않는다.
   - LF를 target에 concat해서 정답지처럼 복사하게 만들지 않는다.

## 표기 규칙
- 문서에서 canvas는 사람이 읽기 쉽게 `1920×1088 (W×H)`로 적는다.
- 코드 tuple과 tensor shape 설명에서는 **반드시 H×W 순서 여부를 명시**한다.
  - 예: `canvas_hw=(1088, 1920)`
- frame/video tensor 기본 표기는 `B, C, T, H, W`로 고정한다.

## 실제 구현 경로 결정
이번 v1에서 Ralph가 선택해야 하는 실제 구현 route는 둘 중 하나가 아니라 아래 하나뿐이다.

### 채택
- `HRVO/models/wan_outpaint_model.py`에서 **stock WanModel을 감싸거나 필요한 block만 local CAA-aware wrapper로 교체**한다.
- selected layer에서만 CAA stage를 추가한다.
- stock self-attn / text cross-attn / FFN 파라미터는 freeze한다.

### 명시적 비채택
- `diffsynth/diffsynth/models/wan_video_dit.py`의 `enable_layout_attn` path 확장
- `WanOutpaintLayoutAttention` 재사용
- `diffsynth/diffsynth/models/wan_video_outpaint_*` 계열을 중심으로 이번 구조를 얹는 방식

즉, **legacy layout-attn path를 개조하는 것이 아니라 HRVO 로컬 CAA path를 세운다.**

## CAA block contract
기본 Wan block:

```text
Norm / AdaLN
→ Self-Attn
→ Text Cross-Attn
→ FFN
```

HRVO v1 block:

```text
h = h + SelfAttn_frozen(Norm1(h))
u = Norm_CA(h)

h_anchor = AnchorAttn_trainable(Q=u, KV=anchor_tokens, pos=target-anchor)
h_lf     = GlobalLFAttn_trainable(Q=u, KV=global_lf_tokens, pos=target-global)

h = h + ZeroProj(gamma_anchor * h_anchor + gamma_lf * h_lf)
h = h + TextCrossAttn_frozen(Norm_Text(h), text_tokens)
h = h + FFN_frozen(Norm_FFN(h))
```

## Branch 역할 분리
### Anchor-Attn
- source/anchor와의 구조 연결
- overlap boundary continuity
- reliable visual reference branch

### Global-LF-Attn
- full canvas coarse layout consistency
- color / large structure / background direction성 유지
- 낮은 신뢰도의 global guide branch

## 기본 초기값 / 추천값
- `gamma_anchor = 1.0`
- `gamma_lf = 0.2 ~ 0.5`
- `ZeroProj = zero-init`
- default canvas layers:
  - 40-layer Wan: `10,15,20,25`
  - 30-layer Wan: `8,12,16,20`
- 모든 block에 넣지 않고 **middle layers only**

## 구현 비목표 (Non-goals)
- SAM 기반 anchor extraction
- old layout-attn stack 재사용
- VACE internal adapter 수정
- full-finetuning 확대
- 복잡한 sequential visual-branch 설계
- complexity-aware tile placement를 v1 필수로 승격

## Reference repo 사용 원칙
### `diffsynth/`에서 가져올 수 있는 것
- stock Wan runtime contract
- launcher 관례
- tiled inference runtime의 일반적 구조 감각

### `diffsynth/`에서 가져오면 안 되는 것
- SAM-required CLI surface
- layout_attn checkpoint contract
- old outpaint training/inference shell naming and assumptions

### `FYC/`에서 참고만 할 것
- outpainting 문제 설정 출발점
- round-based expansion intuition
- seam/merge 감각

### `FYC/`에서 가져오면 안 되는 것
- SAM path
- dynamic overlap-ratio 중심 설계
- 제한적인 old round helper 구조

## Ralph 구현 완료 판정
- Wan2.1 / VACE 역할 분리가 코드 구조와 CLI에 명확히 반영된다.
- CAA가 block 내부 `Self-Attn 이후 / Text Cross-Attn 이전`에만 삽입된다.
- Anchor / LF branch가 parallel임이 코드와 주석 모두에서 확인된다.
- `no SAM / no old layout-attn / no LoRA`가 명시적 guardrail로 남는다.
- `wan_outpaint_model.py`가 legacy `enable_layout_attn` path에 의존하지 않는다.
