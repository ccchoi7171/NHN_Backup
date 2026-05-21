# Wan2.1 DiT 기반 FollowYourCanvas Outpainting 구현 정리

## 1. 프로젝트 맥락
- 이 repo는 **기존 FollowYourCanvas 계열 outpainting 방법론을 Wan2.1 DiT 백본 위로 옮겨오는 작업**을 진행 중이다.
- 원래 FollowYourCanvas의 흐름은 상대적으로 **UNet 친화적 구조**에 가까웠고, 현재 구현은 이를 **DiT 구조에 더 자연스럽게 맞추는 방향**으로 정리한 것이다.
- 특히 inference에서 가능성을 확인했기 때문에, 이번 구현은 **DiT의 장점을 더 직접적으로 살리는 단일 LayoutAttn 경로**로 정리하는 데 초점을 둔다.

## 2. 이번 구현의 핵심
- 기존 v1/v2 공존 경로는 정리되었고, 현재는 **LayoutAttn 단일 경로**만 사용한다.
- 즉, LayoutAttn v2가 최종 기본 구조로 승격된 상태다.
- v2의 핵심 구조는 다음과 같다.
  - 블록 순서: `Self-Attn -> LayoutAttn -> Text-Attn -> FFN`
  - LayoutAttn 내부 기능:
    - coarse / fine layout token 사용
    - `relative_position_emb` 기반 geometry modulation
    - `known / seam / unknown` token-role gating
  - inference 개선 범위:
    - 여전히 tile-wise 추론 유지
    - 여전히 round당 anchor encode 1회 유지
    - global canvas memory / generated-neighbor memory는 넣지 않음
    - Gaussian merge 앞에서 overlap 구간만 seam synchronization 수행 가능

## 3. 실제 핵심 파일 위치
### 모델 / 레이아웃 계층
- `diffsynth/models/wan_video_outpaint_layout.py`
  - layout 스택 facade
- `diffsynth/models/wan_video_outpaint_attention.py`
  - `WanOutpaintLayoutAttention` 구현
- `diffsynth/models/wan_video_outpaint_contract.py`
  - `LayoutConditioningPayload` 계약
- `diffsynth/models/wan_video_outpaint_layout_encoder.py`
  - SAM / ExplicitLayoutExtractor / LayoutQFormer
- `diffsynth/models/wan_video_outpaint_rre.py`
  - RRE 관련 인코딩
- `diffsynth/models/wan_video_dit.py`
  - Wan DiT block seam

### 파이프라인 계층
- `diffsynth/pipelines/wan_video_outpaint.py`
  - 학습/추론 공통 outpaint 파이프라인
- `diffsynth/pipelines/wan_video_outpaint_condition_builder.py`
  - latent / token-role / mask 생성
- `diffsynth/pipelines/wan_video_outpaint_sample_builder.py`
  - sample / geometry 구성

### 학습 경로
- `examples/wanvideo_outpaint/model_training/train.py`
  - 학습 CLI
- `examples/wanvideo_outpaint/model_training/train_runtime.py`
  - 학습 런타임
- `examples/wanvideo_outpaint/model_training/train_support.py`
  - checkpoint / resume 지원
- `examples/wanvideo_outpaint/model_training/train_validation.py`
  - 학습 검증 보조

### 추론 경로
- `examples/wanvideo_outpaint/inference/infer.py`
  - 추론 CLI
- `examples/wanvideo_outpaint/inference/infer_runtime.py`
  - 추론 런타임
- `examples/wanvideo_outpaint/inference/infer_rounds.py`
  - round / tile 실행 루프
- `examples/wanvideo_outpaint/inference/infer_support.py`
  - tile state / helper

### 검증 도구
- `examples/wanvideo_outpaint/tools/validate_layout_stack.py`
- `examples/wanvideo_outpaint/tools/validate_infer_round_engine.py`
- `examples/wanvideo_outpaint/tools/validate_sample_condition_flow.py`

## 4. 학습 과정이 어떻게 구현되었는가
### 4.1 진입점
- 학습은 `train.py`에서 CLI 인자를 받고,
- 실제 파이프라인 구성 및 학습 루프는 `train_runtime.py`에서 수행한다.
- checkpoint 저장/복구는 `train_support.py`가 담당한다.

### 4.2 데이터 / 샘플 계약
- 현재 학습 계약은 그대로 **anchor-target pair** 기반이다.
- 즉,
  - raw clip에서
  - 하나의 anchor window와
  - 하나의 target window를 만들고,
  - 이를 outpainting 학습 샘플로 쓴다.
- 이번 변경에서도 다음은 요구하지 않는다.
  - multi-target 학습
  - generated neighbor tile 입력
  - global context memory

### 4.3 latent / mask / role 생성
- `wan_video_outpaint_condition_builder.py`가 다음을 만든다.
  - `input_latents`
  - `condition_latents`
  - `condition_mask_latents`
  - `unknown_mask_latents`
  - `condition_mask_tokens`
  - `condition_token_roles`
- 여기서 `condition_token_roles`는 각 토큰이
  - known
  - seam
  - unknown
  중 어디에 속하는지를 나타낸다.
- 즉, 현재 LayoutAttn 경로에서 필요한 role 정보는 DiT 내부가 아니라 **condition builder 단계에서 미리 준비**된다.

### 4.4 layout payload 생성
- `wan_video_outpaint.py`에서 anchor 쪽 정보를 layout branch 입력으로 조립한다.
- 흐름은 다음과 같다.
  - `anchor_video`
  - `SAMLayoutEncoder`
  - `ExplicitLayoutExtractor`
  - `LayoutQFormer`
  - `layout_tokens_pre_rre`
  - `RREEncoder(relative_position)`
  - `build_layout_conditioning_payload(...)`
- 최종 payload는 `LayoutConditioningPayload`로 정리되며,
  - layout token memory
  - relative position embedding
  - `condition_token_roles`
  를 함께 운반한다.

### 4.5 DiT 내부 학습 처리
- 실제 denoising block seam은 `wan_video_dit.py`에서 바뀐다.
- layout branch가 self-attention 뒤에 순차적으로 들어간다.
- `wan_video_outpaint_attention.py`의 `WanOutpaintLayoutAttention`이 단일 기본 경로로 동작한다.
- 현재 LayoutAttn 경로에서는 다음이 적용된다.
  - coarse / fine layout source 사용
  - `relative_position_emb` 기반 geometry modulation
  - known/seam/unknown gating
- 하지만 loss 자체는 baseline과 최대한 가깝게 유지한다.
  - known region은 condition latent 유지
  - unknown region 위주로 loss 계산

### 4.6 학습 CLI
- 기존 학습 CLI는 유지하고, inference-time seam 보정 관련 옵션으로 `--seam_sync_strength`만 둔다.

### 4.7 학습 CLI 예시
```bash
python examples/wanvideo_outpaint/model_training/train.py \
  --dataset_metadata_path /path/to/train.csv \
  --output_dir /path/to/output \
  --sam_checkpoint_path /path/to/sam_vit_b.pth
```

## 5. 추론 과정이 어떻게 구현되었는가
### 5.1 진입점
- 추론은 `infer.py`에서 CLI 인자를 받고,
- `infer_runtime.py`에서 파이프라인을 구성하고,
- `infer_rounds.py`에서 round / tile 단위 실행을 담당한다.

### 5.2 전체 캔버스 구성
- 입력 source clip을 더 큰 캔버스 위에 배치한다.
- source가 이미 존재하는 영역은 known region으로 유지한다.
- outpainting은 unknown region만 확장하도록 구성된다.

### 5.3 round 단위 layout 준비
- 각 round마다 anchor crop을 **한 번만 encode**한다.
- 이 결과로 얻은 `layout_tokens_pre_rre`를 해당 round의 tile들이 공유한다.
- 따라서 inference는 계속 **tile-wise VRAM 이점**을 유지한다.

### 5.4 tile 단위 conditioning
- 각 tile마다 다음 정보를 만든다.
  - tile condition latents
  - tile mask tokens
  - `condition_token_roles`
  - `relative_position`
  - `relative_position_emb`
- 이후 `build_layout_conditioning_payload(...)`로 DiT가 바로 사용할 layout payload를 만든다.

### 5.5 tile denoising
- 각 tile은 독립적으로 denoise 된다.
- 현재 LayoutAttn 경로에서는 다음만 사용한다.
  - shared anchor layout tokens
  - current tile relative geometry
  - current tile token-role mask
- 의도적으로 넣지 않은 것:
  - full global canvas memory
  - full cross-tile attention
  - generated neighboring tile memory

### 5.6 seam synchronization
- 기본 merge는 여전히 Gaussian merge다.
- 다만 merge 전에 overlap 구간 latent를 가볍게 동기화하는 옵션을 둘 수 있다.
- 이 동기화는 `seam_sync_strength`로 조절되며,
  - overlap / seam 부근에만 제한적으로 작동하고,
  - known region reclamp 정책은 유지된다.

### 5.7 추론 CLI
- 기존 추론 CLI는 유지하고, inference-time seam 보정용으로 `--seam_sync_strength`를 둔다.

### 5.8 추론 CLI 예시
```bash
python examples/wanvideo_outpaint/inference/infer.py \
  --source_video /path/to/input.mp4 \
  --prompt "high resolution cinematic outpainting" \
  --output_path /path/to/output.mp4 \
  --sam_checkpoint_path /path/to/sam_vit_b.pth \
  --checkpoint_path /path/to/checkpoint-final.pt \
  --seam_sync_strength 0.5
```

## 6. 이번 구현에서 중요한 점
- v1 legacy path는 제거되었고, LayoutAttn은 단일 기본 구조로 고정되었다.
- 학습 계약은 여전히 anchor-target pair 기반이다.
- 추론은 여전히 tile-wise이며, full global attention으로 가지 않는다.
- 즉, **FollowYourCanvas의 구조적 아이디어는 유지하면서, LayoutAttn seam만 더 DiT스럽게 바꾼 구현**이라고 보면 된다.

## 7. 검증 요약
이번 세션에서 다음 항목들을 검증했다.
- python compile 검증
- `validate_sample_condition_flow.py`
- `validate_infer_round_engine.py`
- `validate_layout_stack.py`
- train CLI help에서 신규 flag 노출 확인
- infer CLI help에서 신규 flag 노출 확인
- train parser smoke
- infer parser smoke
- `git diff --check`
- `nvidia-smi -L`로 GPU 0~7 확인
- 보고서 필수 키워드 확인

## 8. 실무적으로 보면
- train / infer 모두 단일 LayoutAttn 구조로 고정되어, 실험 경로와 운영 경로가 더 단순해졌다.
- train / infer 모두 기존 CLI 위에서 제어되므로 운영 동선이 단순하다.
- 코드도 새 스크립트를 많이 만들지 않고, 기존 outpaint 경로 내부에서 정리하는 방식으로 유지했다.
