# CAA Architecture: Anchor-Attn + Global-LF-Attn

## 중요 구조 명시: 별도 DiT block 추가가 아님

본 구조는 DiT block과 DiT block 사이에 새로운 transformer block을 삽입하는 방식이 아니다. 기존 Wan DiT block 내부에서 Self-Attn이 끝난 직후, Text Cross-Attn으로 넘어가기 전에 Self-Attn 이후 hidden state를 query로 사용하여 Anchor-Attn branch와 Global-LF-Attn branch가 병렬로 분기된다. 두 branch output은 gated residual fusion으로 다시 hidden state에 더해지고, 이후 기존 frozen Text Cross-Attn과 FFN으로 진행된다.

따라서 구현상 하나의 `nn.Module`로 묶을 수는 있지만, 아키텍처적으로는 독립적인 추가 transformer block이 아니라 Wan DiT block 내부의 visual condition attention branches로 취급한다.


## 1. 목적

CAA(Canvas-Anchor Attention)는 Wan2.1 DiT block 내부에서 target token이 두 종류의 visual condition을 참조하도록 하는 trainable adapter이다.

```text
Anchor-Attn:
source/anchor와의 구조적 연결성 담당

Global-LF-Attn:
full canvas의 coarse layout consistency 담당
```

두 branch는 parallel이다. Global-LF branch와 Anchor branch는 신뢰도와 역할이 다르기 때문에 sequential하게 연결하지 않는다.

## 2. Block 위치

기존 Wan2.1 block:

```text
h
↓
LayerNorm / AdaLN
↓
Self-Attn
↓
Text Cross-Attn
↓
FFN
```

v1 구조:

```text
h
↓
Norm1 / AdaLN
↓
Self-Attn                         frozen
↓
residual

↓
Norm_CA
↓
Anchor-Attn / Global-LF-Attn      trainable, parallel
↓
gated residual add

↓
Norm_Text
↓
Text Cross-Attn                   frozen

↓
Norm_FFN
↓
FFN                               frozen
```

Pseudo:

```python
h = h + self_attn_frozen(norm1(h))
u = norm_ca(h)

h_anchor = anchor_attn(q=u, kv=anchor_tokens, pos=anchor_pos_info)
h_lf = global_lf_attn(q=u, kv=global_lf_tokens, pos=global_pos_info)

h = h + zero_proj(gamma_anchor * h_anchor + gamma_lf * h_lf)
h = h + text_cross_attn_frozen(norm_text(h), text_tokens)
h = h + ffn_frozen(norm_ffn(h))
```

## 3. Global-LF-Attn

### 3.1 입력

```text
- dense 1920×1088 global LF canvas에서 추출한 tokens
- target token의 final canvas absolute position
- global LF token의 final canvas absolute position
- target-global relative position bias
- global LF confidence / gate
```

global LF full canvas는 1920×1088 dense video 형태이다. 단, high-frequency는 강하게 제거되어야 한다.

### 3.2 QKV

```text
Q_global = Wq_global(u)

K_global = Wk_global(
    global_lf_token
    + global_abs_pos_embedding
    + global_type_embedding
)

V_global = Wv_global(
    global_lf_token_content
)
```

K에는 position/type identity를 강하게 반영한다. V에는 content feature 중심으로 둔다.

### 3.3 Attention score

```text
score_ij = q_i · k_j / sqrt(d)
         + b_global(target_abs_i, global_abs_j, global_abs_j - target_abs_i)
         + confidence_bias_global
```

absolute coordinate는 full canvas상의 위치를 알려주고, relative offset은 target token이 해당 LF token을 어떤 관계로 해석해야 하는지 알려준다.

### 3.4 Global LF를 과신하지 않는 장치

```text
- γ_lf 초기값은 γ_anchor보다 작게 둔다.
- global LF dropout 적용 가능.
- global LF에 random blur / noise / color jitter 적용 가능.
- 학습 시 GT-derived LF만 쓰지 않고 추후 VACE-predicted LF mix 가능.
- LF와 GT target 사이의 direct L1/L2 reconstruction loss 금지.
- Global-LF-Attn output은 ZeroProj를 통과한다.
```

권장 초기값:

```text
γ_anchor = 1.0
γ_lf = 0.2 ~ 0.5
ZeroProj = zero-initialized Linear
```

## 4. Anchor-Attn

### 4.1 입력

```text
- anchor video / source video
- Wan VAE latent 기반 anchor structure tokens
- target과 anchor의 relative position
- overlap direction / boundary relation
```

SAM encoder는 사용하지 않는다.

### 4.2 Anchor sampling

```text
anchor width:  512 ~ 1080
anchor height: 512 ~ 1080

target size: 512×512
min target-anchor overlap: 128px
direction ∈ {left, right, top, bottom}
```

각 direction이 dataset 전체에서 고르게 sampling되도록 direction bucket counter를 둔다.

### 4.3 QKV

```text
Q_anchor = Wq_anchor(u)

K_anchor = Wk_anchor(
    anchor_token
    + anchor_pos_embedding
    + target_anchor_relative_embedding
    + anchor_type_embedding
)

V_anchor = Wv_anchor(
    anchor_token_content
)
```

### 4.4 Attention score

```text
score_ij = q_i · k_j / sqrt(d)
         + b_anchor(target_abs_i, anchor_abs_j, anchor_abs_j - target_abs_i)
         + overlap_direction_bias
```

## 5. Fusion

```text
h_ca = ZeroProj(
    γ_anchor · h_anchor
  + γ_lf · h_lf
)

h = h + h_ca
```

주의:

```text
- Anchor-Attn과 Global-LF-Attn은 sequential하게 연결하지 않는다.
- 둘 다 같은 target hidden u를 query로 사용한다.
- 두 branch의 역할은 gate로 조절한다.
```

## 6. Shape 정합

```text
u:        [B, N_target, D]
h_anchor: [B, N_target, D]
h_lf:     [B, N_target, D]
h_ca:     [B, N_target, D]
```

Text Cross-Attn으로 넘어가는 hidden shape는 기존 Wan block과 동일해야 한다.

## 7. Bottleneck

Wan hidden dim이 클 수 있으므로 bottleneck cross-attn을 config로 지원한다.

```text
adapter_inner_dim = 1024 or 1536
```

구조:

```text
Q: D → d_inner
K: D_cond → d_inner
V: D_cond → d_inner
Attention in d_inner
Out: d_inner → D
```

## 8. 삽입 layer

모든 block에 넣지 않는다. 일부 middle block에만 넣는다.

```text
For 40-layer Wan:
canvas_layers = [10, 15, 20, 25]

For 30-layer Wan:
canvas_layers = [8, 12, 16, 20]
```

CLI로 조절 가능하게 한다.

```text
--canvas_layers 10,15,20,25
```
