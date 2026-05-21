# 05 Infer

## 목적
이 문서는 Ralph가 `infer.py`와 추론 runtime을 구현할 때 따라야 하는 **two-stage inference contract + legacy incompatibility guardrail**이다.

## 최종 추론 구조

```text
Stage 1: Wan2.1-VACE low-res global prior
Stage 2: Wan2.1 + CAA high-res tiled generation
```

VACE는 final generator가 아니라 **global LF source**다.

## 입력 contract
- input source video: `512×512`
- final canvas: `1920×1088`
- source를 final canvas에서 임의로 키워서 `1080×1080`처럼 취급하지 않는다.

## Stage 1: VACE prior generation
- VACE canvas: `832×480`
- final canvas 안의 source 위치/비율을 VACE canvas에 동일하게 매핑한다.
- source 512×512는 VACE canvas에서 **대략 227×227 center placement**를 기본으로 사용한다.

```text
512×512 input
→ ~227×227 source in 480×832 VACE canvas
→ Wan2.1-VACE outpainting
→ 480×832 output_raw.mp4
```

## Stage 2: LF projection + CAA tiled generation

```text
VACE output 480×832
→ 1920×1088 projection
→ strong low-pass
→ global LF canvas
→ target window별 Wan2.1 + CAA denoising
```

각 target window는 다음을 받는다.
- `noisy_target_latent`
- `masked_target_latent`
- `binary_mask_latent`
- `anchor_tokens`
- `global_lf_tokens`
- `target-anchor position`
- `target-global position`
- weak/frozen text condition

## anchor policy
### Round 1
- anchor = original source video

### Round 2+
- anchor = previous round generated canvas region
- round가 깊어질수록 anchor error accumulation 가능성을 항상 의식한다.
- 필요하면 round가 깊어질수록 anchor confidence를 낮추고 LF 중요도를 올리는 실험을 분리한다.

## tile policy
- tile size: `512×512`
- tile overlap: `>=128 px`
- grid origin / overlap / crop boundary는 16-aligned를 유지한다.
- v1은 **regular grid tiling**부터 시작한다.
- complexity-aware tile placement는 optional future item이다.

## merge / reclamp policy
- overlap 영역은 Gaussian weighted merge를 기본으로 한다.
- known region은 필요 시 reclamp하여 drift를 줄인다.
- merge 전략은 fancy한 새 구조보다 일관성과 재현성을 우선한다.

## LF token simplification
- v1에서는 full canvas LF token 대신 current target position crop token을 써도 된다.
- 단, 아래 정보는 유지해야 한다.
  - target absolute position
  - LF absolute position
  - target-LF relative position

## `infer.py` 필수 CLI
- `--input_video`
- `--prompt`
- `--vace_model_path`
- `--wan_model_path`
- `--caa_checkpoint`
- `--output_dir`
- `--final_width`
- `--final_height`
- `--tile_size`
- `--tile_overlap`
- `--lf_mode`
- `--num_rounds`
- `--seed`
- `--guidance_scale`
- `--text_strength`

## legacy incompatibility guardrail
다음 경로는 직접 재사용 대상이 아니다.
- old SAM-required inference CLI
- old layout-attn checkpoint contract
- old `wanvideo_outpaint` inference shell assumptions
- legacy `diffsynth/examples/wanvideo_outpaint/inference/infer.py`

즉, 과거 runnable surface가 있다고 해도 **이번 HRVO CAA 구조와 호환된다고 가정하면 안 된다.**

## 필수 검증 매트릭스
### Unit / helper checks
- VACE 227 center placement helper 검증
- LF projection shape / coordinate parity 검증
- tile planning overlap / alignment 검증

### Integration checks
- 1-sample end-to-end inference smoke
- round 1 anchor provenance 확인
- crop-token LF path에서도 abs/rel position 유지 확인
- legacy layout-attn checkpoint dependency가 없는지 확인

### Output checks
- debug artifact에 stage1 raw output, projected LF, final output가 분리 저장되는지
- merge / reclamp가 known region contract를 깨지 않는지

## inference shell deliverable 요구사항
Ralph는 최종적으로 `HRVO/scripts/infer_hrvo.sh` 수준의 **재현 가능한 inference shell 하나**를 제공해야 한다.

필수 조건:
- HRVO 최종 `infer.py` 직접 호출
- input video / prompt / checkpoint / output dir 인자 노출
- LF mode / round / tile overlap 설정 가능
- 단일 샘플 기준으로 바로 실행 가능
- legacy `diffsynth/examples/wanvideo_outpaint/inference/infer.py`를 호출하지 않음

## v1에서 일부러 미룰 것
- complexity-aware tile placement 필수화
- 복잡한 multi-anchor policy
- aggressive multi-round auto-tuning
- legacy checkpoint compatibility layer

## Ralph 구현 완료 판정
- VACE가 stage-1 prior generator로만 남는다.
- stage-2가 Wan2.1 + CAA tiled generation으로 분리된다.
- tile / overlap / merge / reclamp 규칙이 명확하다.
- old legacy inference path와의 비호환성이 문서/코드에 분명하다.
- 최종 inference shell이 새로운 `infer.py`를 직접 호출한다.
