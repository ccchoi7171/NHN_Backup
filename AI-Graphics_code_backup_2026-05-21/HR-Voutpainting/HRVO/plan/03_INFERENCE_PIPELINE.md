# Inference Pipeline

## 1. 전체 구조

추론은 두 단계로 진행한다.

```text
Stage 1:
Wan2.1-VACE로 low-res global outpainting 생성

Stage 2:
Wan2.1 + CAA로 high-res spatial-window generation
```

VACE는 최종 output generator가 아니다. VACE output은 global low-frequency prior를 만들기 위한 source이다.

## 2. 입력

```text
input source video: 512×512
final canvas: 1920×1088
```

source 512×512는 final canvas에서도 512×512로 유지한다. source를 1080×1080으로 키우면 안 된다.

## 3. Stage 1: VACE low-res outpainting

VACE canvas:

```text
width = 832
height = 480
```

final canvas의 source 위치와 비율을 VACE canvas에 동일하게 매핑한다.

```text
final source:
512×512 in 1920×1088

VACE source size:
512 * 832 / 1920 ≈ 222
512 * 480 / 1088 ≈ 226
```

즉 입력 source를 약 227×227 정도로 downsample하여 VACE canvas에 배치한다.

```text
512×512 input
→ ~227×227 source in 480×832 canvas
→ Wan2.1-VACE outpainting with text prompt
→ 480×832 output_raw.mp4
```

## 4. Stage 2: VACE output → Global LF Canvas

```text
VACE 480×832 output
→ 1920×1088 coordinate projection
→ high-frequency removal
→ global LF canvas
```

이 과정은 단순 upscaling이 아니다. 목적은 frequency-band separation이다.

LF 후보:

```text
resize_only:
  scale=1920:1088:flags=bicubic

gaussian_sigma20:
  scale=1920:1088:flags=bicubic,gblur=sigma=20

gaussian_sigma40:
  scale=1920:1088:flags=bicubic,gblur=sigma=40

downup_240x136:
  scale=240:136:flags=area,scale=1920:1088:flags=bicubic

downup_120x68:
  scale=120:68:flags=area,scale=1920:1088:flags=bicubic

downup_60x34:
  scale=60:34:flags=area,scale=1920:1088:flags=bicubic
```

기본 후보는 `gaussian_sigma40` 또는 `downup_60x34`이다.

## 5. High-res spatial window generation

```text
final canvas: 1920×1088
tile size: 512×512
tile overlap: >= 128px
```

각 spatial window는 다음 정보를 받는다.

```text
main input:
- noisy target latent
- masked target latent
- binary mask

condition:
- anchor tokens
- global LF tokens / LF crop
- target-anchor position info
- target-global position info
- weak/frozen text condition
```

## 6. Anchor 준비

Round 1에서는 original source video가 anchor이다.

```text
round 1 anchor:
input source 512×512
```

Round 2 이후에는 이전 round의 생성 결과를 anchor로 사용할 수 있다.

```text
round 2 anchor:
round 1 generated canvas region

round k anchor:
previous round generated result
```

Anchor encoder:

```text
anchor video
→ Wan VAE latent
→ anchor token projection / resampler
→ anchor_tokens
```

SAM은 사용하지 않는다.

## 7. Global LF 준비

Global LF는 full canvas 기준 1920×1088 dense video이다.

v1에서는 구현 단순성을 위해 target window 위치의 LF crop을 사용해도 된다. 단, global absolute coordinate와 target-global relative position 정보는 반드시 유지한다.

```text
global LF canvas
→ current target window position crop
→ encode
→ global_lf_tokens
```

## 8. Denoising

각 target window는 Wan2.1 + CAA로 생성된다.

```text
Self-Attn:
target 내부 coherence

Anchor-Attn:
source/anchor와 구조 연결

Global-LF-Attn:
본인 target 위치의 LF prior 참조

Text Cross-Attn:
frozen, weak semantic support
```

Global-LF-Attn은 target을 LF에 맞춰 복사하는 branch가 아니다. denoising 과정에서 자연스럽게 전역 정보가 유입되는 guide branch이다.

## 9. Gaussian weighted merge

각 denoise step마다 overlap되는 tile 영역은 Gaussian weighted merge를 적용한다.

```text
각 tile이 같은 global LF canvas와 anchor memory를 참조
→ 유사한 coarse structure를 생성
→ Gaussian merge가 더 자연스럽게 작동
```

## 10. Complexity-aware tile placement optional

추론 확장안으로 complexity-aware tile placement를 고려한다.

```text
1. global LF canvas에서 복잡도가 높은 영역 계산
2. 복잡도가 높은 부분이 tile overlap seam에 오지 않도록 window 배치
3. anchor-target overlap >= 128px 유지
4. spatial window끼리 overlap >= 128px 유지
5. round 단위로 생성
```

복잡도 기준 후보:

```text
- LF gradient magnitude
- edge density of LF
- temporal motion magnitude
- color variance
```

v1은 기본 grid tiling부터 시작한다.

## 11. Round-based inference

```text
Round 1:
original source anchor 기준으로 주변 windows 생성

Round 2:
round 1 output을 새로운 anchor로 사용

Round k:
previous round output을 reliable anchor로 가정하고 확장
```

주의:

```text
- previous round error가 누적될 수 있음
- round가 늘수록 global LF branch의 중요도가 커짐
- anchor confidence는 round가 깊어질수록 낮출 수 있음
```

## 12. Infer CLI

필수 옵션:

```text
--input_video
--prompt
--vace_model_path
--wan_model_path
--caa_checkpoint
--output_dir
--final_width 1920
--final_height 1088
--tile_size 512
--tile_overlap 128
--lf_mode gaussian_sigma40
--num_rounds
--seed
--guidance_scale
--text_strength
```
