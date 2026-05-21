# Code Structure Plan

## 1. 기준 repo

```text
/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/diffsynth
```

기존 diffsynth 내부 구현을 참고하되, 기능별 파일 분리를 명확히 한다.

## 2. 추천 파일 구조

```text
examples/wanvideo_outpaint_caa/
  train.py
  infer.py

  configs/
    train_default.yaml
    infer_default.yaml

  data/
    video_dataset.py
    sample_builder.py
    anchor_sampler.py
    target_sampler.py
    global_lf_builder.py
    mask_builder.py
    position_builder.py

  models/
    caa_wan_model.py
    visual_condition_attention.py
    anchor_attention.py
    global_lf_attention.py
    position_bias.py
    condition_encoders.py
    zero_init.py

  inference/
    vace_global_prior.py
    lf_projection.py
    tile_planner.py
    tiled_infer.py
    merge.py
    round_manager.py

  scripts/
    make_lf_train_sample.sh
    make_lf_vace_output.sh
    smoke_train.sh
    smoke_infer.sh

  utils/
    video_io.py
    ffmpeg_utils.py
    checkpoint.py
    wandb_utils.py
    logging_utils.py
    seed.py

  README.md
```

## 3. Data modules

### video_dataset.py

```text
- CSV 로드
- video path / caption 파싱
- frame sampling
- 1080×1920 video 로드
- 1920×1088 정렬
```

### sample_builder.py

```text
- 하나의 training sample 전체 생성
- anchor / target / LF / mask / position info 통합
```

Output dict 예시:

```python
{
    'noisy_target_latent': ...,
    'masked_target_latent': ...,
    'binary_mask': ...,
    'anchor_tokens': ...,
    'global_lf_tokens': ...,
    'target_pos': ...,
    'anchor_pos': ...,
    'global_lf_pos': ...,
    'caption': ...,
    'meta': {...},
}
```

### anchor_sampler.py

```text
- anchor crop size sampling: 512~1080
- anchor position sampling
- final canvas coordinate 저장
```

### target_sampler.py

```text
- target 512×512 sampling
- direction balancing
- min overlap 128px 보장
- target-anchor relative info 생성
```

### global_lf_builder.py

```text
- training LF 생성
- GT → virtual 832×480 → 1920×1088 → low-pass
- lf_mode 관리
```

### mask_builder.py

```text
- target 내 known/unknown binary mask 생성
- latent mask downsample
- loss mask 생성
```

### position_builder.py

```text
- target token absolute position
- anchor token absolute position
- global LF token absolute position
- target-anchor relative offset
- target-global relative offset
- direction / overlap metadata
```

## 4. Model modules

### caa_wan_model.py

```text
- 기존 Wan2.1 model wrapping 또는 subclassing
- selected canvas_layers에 visual condition attention branches 삽입
- 기존 Wan modules freeze
```

### visual_condition_attention.py

```text
- Self-Attn 이후 visual condition attention stage
- Anchor-Attn / Global-LF-Attn parallel fusion
```

Pseudo:

```python
class VisualConditionAttention(nn.Module):
    def forward(h, anchor_tokens, global_lf_tokens, pos):
        u = norm_ca(h)
        h_anchor = anchor_attn(u, anchor_tokens, pos)
        h_lf = global_lf_attn(u, global_lf_tokens, pos)
        h_ca = zero_proj(gamma_anchor * h_anchor + gamma_lf * h_lf)
        return h + h_ca
```

### anchor_attention.py

```text
- Q = target hidden
- K,V = anchor tokens
- target-anchor relative position bias
```

### global_lf_attention.py

```text
- Q = target hidden
- K,V = global LF tokens
- target-global absolute/relative position bias
- low confidence gate
```

### position_bias.py

```text
- relative position bias 계산
- bucketed bias 또는 MLP bias 구현
```

v1 추천은 bucketed relative bias이다.

### condition_encoders.py

```text
- Wan VAE latent 기반 anchor token projection
- global LF video token projection
- resampler / pooling / patch projection
```

## 5. Inference modules

### vace_global_prior.py

```text
- 512×512 input source를 480×832 VACE canvas에 배치
- text prompt와 함께 Wan2.1-VACE outpainting 실행
- output_raw.mp4 저장
```

### lf_projection.py

```text
- VACE output 480×832 → global LF 1920×1088
- LF mode 적용
```

### tile_planner.py

```text
- 기본 grid tile planning
- overlap >= 128px
- optional complexity-aware tile placement
```

### tiled_infer.py

```text
- 각 spatial window denoising
- CAA condition 주입
```

### merge.py

```text
- denoise step마다 overlap gaussian weighted merge
- 최종 tile merge
```

### round_manager.py

```text
- round1 / round2 / ... 관리
- previous round output을 next round anchor로 사용
```

## 6. Code quality

```text
- hard-coded path 최소화
- CLI로 모든 핵심 옵션 제어
- shape assertion 추가
- 원본 Wan 구조를 불필요하게 수정하지 않음
- smoke/test 임시 코드는 최종 제거
- 공개 가능한 수준의 코드 정리
```
