# Ablation Plan

## 1. LF mode ablation

```text
1. resize_only
2. gaussian_sigma20
3. gaussian_sigma40
4. downup_240x136
5. downup_120x68
6. downup_60x34
```

평가 기준:

```text
- pseudo-GT처럼 너무 선명한가?
- 큰 구조와 색감은 남는가?
- edge / texture / small detail은 사라지는가?
- target tile이 LF를 그대로 복사하려는 경향이 있는가?
- global consistency가 좋아지는가?
```

## 2. Branch ablation

```text
A. baseline Wan2.1 without CAA
B. + Anchor-Attn only
C. + Global-LF-Attn only
D. + Anchor-Attn + Global-LF-Attn parallel
```

예상:

```text
Anchor only:
source 연결성은 좋아질 수 있으나 먼 영역 global consistency는 약할 수 있음

Global LF only:
전체 구조는 좋아질 수 있으나 source와의 경계 연결은 약할 수 있음

Anchor + Global:
두 장점이 결합될 가능성
```

## 3. Parallel vs Sequential

현재 기본은 parallel이다.

비교:

```text
A. parallel:
   h_anchor = AnchorAttn(u)
   h_lf = GlobalLFAttn(u)

B. anchor → global:
   u_anchor = u + AnchorAttn(u)
   h_lf = GlobalLFAttn(u_anchor)

C. global → anchor:
   u_lf = u + GlobalLFAttn(u)
   h_anchor = AnchorAttn(u_lf)
```

현재 판단:

```text
Parallel이 가장 안전하다.
Global LF는 predicted/coarse prior이고 anchor는 reliable source reference이므로,
둘 중 하나가 다른 branch의 query를 오염시키지 않도록 한다.
```

## 4. CAA insertion layer

비교:

```text
A. middle 4 layers
B. middle 8 layers
C. every 5 layers
D. all layers
```

기본:

```text
middle 4 layers
```

## 5. Text strength

Text Cross-Attn은 frozen이다.

비교:

```text
A. prompt dropout 90%
B. prompt dropout 70%
C. prompt dropout 50%
D. always caption
```

현재 판단:

```text
high-res tile stage에서는 text보다 global LF와 anchor가 중요하다.
text semantic은 VACE low-res prior에 이미 일부 반영된다.
```

## 6. Adapter dimension

비교:

```text
A. full dim
B. bottleneck 1536
C. bottleneck 1024
D. bottleneck 768
```

## 7. Gate initialization

비교:

```text
A. γ_anchor=1.0, γ_lf=0.5, ZeroProj zero-init
B. γ_anchor=1.0, γ_lf=0.2, ZeroProj zero-init
C. both γ=1.0, ZeroProj zero-init
D. γ zero-init, out non-zero
```

현재 권장:

```text
ZeroProj zero-init
γ_anchor=1.0
γ_lf=0.2~0.5
```

## 8. Global LF confidence

Global LF를 너무 믿지 않도록 다음을 비교한다.

```text
A. no dropout
B. LF token dropout
C. LF feature noise
D. LF color jitter
E. stronger blur randomization
```

중요:

```text
Global LF branch는 복원 branch가 아니다.
LF를 자연스럽게 전역 guide로만 사용하게 해야 한다.
```

## 9. Tile placement

기본:

```text
regular grid with overlap >= 128px
```

확장:

```text
complexity-aware tile placement
```

복잡도 기준:

```text
- LF gradient magnitude
- LF color variance
- temporal change
```

목표:

```text
복잡한 영역이 overlap seam에 걸리지 않도록 배치
```
