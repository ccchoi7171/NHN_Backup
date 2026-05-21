# 03 LF Canvas

## 목적
이 문서는 Global LF branch가 pseudo-GT로 변질되지 않도록 **LF philosophy + train/infer parity contract**를 고정한다.

## LF의 정체성
Global LF는 final target을 복원하는 정답지 branch가 아니다. 역할은 다음 둘뿐이다.
- full canvas의 coarse layout guide
- color / large object / background direction / coarse motion hint

즉 LF는 **global consistency를 돕는 low-confidence visual guide**다.

## LF에 남아야 하는 것
- 전체 색감
- 큰 물체 위치
- 배경 방향성
- coarse motion
- canvas-level layout

## LF에서 사라져야 하는 것
- sharp edge
- texture
- small object detail
- target 세부 구조
- pseudo-GT처럼 보이는 선명한 구조

## train / infer LF parity 표
| 구분 | 입력 | 중간 해상도 | 최종 좌표계 | 후처리 | 목적 |
|---|---|---:|---:|---|---|
| Training LF | GT canvas | virtual 832×480 | 1920×1088 | strong low-pass | inference LF 분포 근사 |
| Inference LF | VACE output | 480×832 | 1920×1088 | 같은 low-pass family | actual global prior |

## Training LF 생성 경로

```text
GT 1920×1088
→ virtual 832×480
→ 1920×1088 coordinate projection
→ strong low-pass
→ dense global LF canvas
```

## Inference LF 생성 경로

```text
Wan2.1-VACE 480×832 output
→ 1920×1088 coordinate projection
→ same low-pass family
→ dense global LF canvas
```

## 지원 LF mode
- `resize_only`
- `gaussian_sigma20`
- `gaussian_sigma40`
- `downup_240x136`
- `downup_120x68`
- `downup_60x34`

### 기본 후보
- `gaussian_sigma40`
- `downup_60x34`

## v1 기본 결정
1. canonical LF 의미는 **dense 1920×1088 full canvas**다.
2. 구현 단순화를 위해 v1에서는 current target 위치의 LF crop token만 써도 된다.
3. 단, 이 경우에도 다음은 반드시 유지한다.
   - target absolute position
   - LF absolute position
   - target-LF relative position
4. 즉, crop을 쓰더라도 **global semantics는 잃으면 안 된다.**

## Global-LF-Attn input contract
- Q = target hidden token
- K = `global_lf_token + global_abs_pos_emb + type_emb`
- V = `global_lf_token content`
- bias = target-global absolute / relative position + confidence term

## LF branch confidence control
- `gamma_lf < gamma_anchor`로 시작
- LF dropout 허용
- LF feature noise 허용
- LF blur/randomization 허용
- LF color jitter 허용
- Global-LF output은 항상 `ZeroProj`를 통과

## 금지 사항
- LF와 target GT 사이 direct reconstruction loss
- LF를 target input에 직접 concat해서 pseudo-GT shortcut 만들기
- LF를 선명하게 유지해서 target copy path로 만드는 것
- training LF와 inference LF가 전혀 다른 분포가 되도록 방치하는 것

## 필수 검증 항목
- train/infer가 같은 `lf_mode` vocabulary를 공유하는지
- projection 이후 canvas 좌표계가 동일한지
- blur/downup semantics가 같은 family인지
- crop token을 쓸 때도 abs/rel position 정보가 남는지
- LF debug artifact가 pseudo-GT처럼 과도하게 선명하지 않은지

## Ralph 구현 완료 판정
- LF가 guide branch라는 철학이 코드와 loss 정의에 반영된다.
- train/infer 모두 같은 `lf_mode` vocabulary를 공유한다.
- LF path가 pseudo-GT shortcut으로 변질되지 않는다.
- full canvas semantics와 crop-token simplification의 경계가 문서/코드에 명확하다.
