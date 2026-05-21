# MainPLAN Index

이 디렉터리는 **구현 직전의 최종 설계 문서**만 담는다.

- `main_analysis/` = FYC / Wan / UCPE 분석 근거
- `MainPLAN/` = 실제 구현 시 따라야 할 계약, 구조, 순서

이번 개정의 목표는 단순 아이디어 정리가 아니다.

> **나중에 Codex나 다른 에이전트가 실제 코드를 구현할 때, 데이터가 어디서 어떻게 들어오고 어떤 텐서가 어떤 함수로 흘러가며 무엇을 loss로 학습하는지까지 헷갈리지 않도록 계약을 고정하는 것**

---

## 최종 목표 한 문장

> **Wan2.1-T2V-1.3B를 베이스로 삼고, stock T2V 경로 위에 masked latent conditioning과 `LayoutAttn` branch를 추가하여, FYC의 outpainting problem setup / LE / RRE / round-wise tiling을 Wan 비디오 outpainting 학습/추론 시스템으로 재정의한다.**

---

## 이번 개정에서 고정한 가장 중요한 10개 invariant

1. **외부 CSV는 `video_path/caption` 또는 `video/prompt` 둘 다 허용**한다.
   - 내부 canonical key는 `video`, `prompt`로 통일한다.
2. `UnifiedDataset`의 **metadata reading은 재사용**하지만,
   **stock `default_video_operator()`는 그대로 쓰지 않는다.**
3. 데이터 loader 단계에서는 **center crop으로 정보를 버리지 않는다.**
   - random temporal clip만 뽑고
   - spatial geometry는 `OutpaintSampleBuilder`가 만든다.
4. v1에서 canonical tensor order는 **`[B, C, T, H, W]`** 다.
5. `condition_mask` semantics는 **known=1, unknown=0** 으로 고정한다.
6. loss는 `condition_mask`가 아니라 **`unknown_mask = 1 - condition_mask`** 에 대해 계산한다.
7. Wan2.1-T2V-1.3B 기준 spatial token 1개는 **16×16 pixel**에 대응하므로,
   **모든 window 경계 / overlap / padding / tile 좌표는 16px grid에 정렬**한다.
8. 학습/추론 모두 **anchor(source) window는 LE 입력**, `condition_video`는 **known overlap만 남긴 target canvas**, `relative_position`은 **anchor-target 6D 기하**로 역할을 분리한다.
9. FYC의 tiled inference는 참고하지만, v1 Wan 구현에서는 **tile별 post-step latent merge가 아니라, tile별 model prediction을 step 내부에서 merge한 뒤 global scheduler step**을 수행한다.
10. `LayoutAttn`은 text cross-attn에 섞지 않고, **`DiTBlock.forward()`의 self-attn residual에 병렬 branch로써 삽입**한다.

---

## 문서 번호 규칙

문서 이름 앞 숫자는 **읽는 순서 + 역할 구간**이다.

- `00` = 메인 인덱스 / 전체 요약
- `10` = 최종 결정
- `20` = 데이터 / 샘플링 규격
- `25` = 텐서 / shape / 좌표 계약
- `30` = 모델 / pipeline / code seam 설계
- `40` = 학습 / 추론 실제 실행 흐름
- `90` = 구현 순서 / 검증 / 완료 기준

즉 폴더를 이름순으로 정렬하면 **곧장 읽는 순서**가 된다.

---

## 추천 읽기 순서

1. `10_FINAL_DECISIONS.md`
   - 무엇을 유지하고 무엇을 버리는지
2. `20_DATA_TASK_PLAN.md`
   - raw video와 caption이 training sample로 어떻게 바뀌는지
3. `25_TENSOR_CONTRACTS.md`
   - 실제 tensor shape, mask semantics, timestep-map shape
4. `30_MODEL_ARCHITECTURE_PLAN.md`
   - Wan/diffsynth 코드에서 무엇을 새로 만들고 어디를 patch하는지
5. `40_TRAINING_INFERENCE_PLAN.md`
   - 학습과 추론이 실제로 어떤 step들을 거치는지
6. `90_IMPLEMENTATION_VALIDATION_PLAN.md`
   - 구현 순서, 마일스톤, 체크리스트

---

## 문서 역할

| 파일 | 역할 |
| --- | --- |
| `10_FINAL_DECISIONS.md` | 최종 방향과 비채택 대안 정리 |
| `20_DATA_TASK_PLAN.md` | raw OpenVid clip -> outpainting sample 규격 |
| `25_TENSOR_CONTRACTS.md` | pixel / latent / token / timestep-map shape 계약 |
| `30_MODEL_ARCHITECTURE_PLAN.md` | Wan DiT 구조 변경, LayoutAttn, loss/model_fn/wiring 설계 |
| `40_TRAINING_INFERENCE_PLAN.md` | 학습/추론 data flow와 tile/round scheduler 규칙 |
| `90_IMPLEMENTATION_VALIDATION_PLAN.md` | 실제 구현 순서, 검증, 실패 해석, 완료 기준 |

---

## 이 MainPLAN이 직접 참조하는 분석 문서

### FYC 분석 문서
- `../main_analysis/FYC_00_ANALYSIS_GUIDE.md`
- `../main_analysis/FYC_10_TRAINING_INPUT_PREPARATION.md`
- `../main_analysis/FYC_20_LE_RRE_ARCHITECTURE.md`
- `../main_analysis/FYC_30_INFERENCE_PIPELINE.md`
- `../main_analysis/FYC_90_WAN_DIT_LAYOUTATTN_INSERTION_POINTS.md`

### Wan2.1 구조 참고 근거
- 별도 Wan2.1 단독 분석 문서는 아직 만들지 않았고, 아래 stock DiffSynth Wan 2.1 코드 경로를 직접 근거로 삼는다.
- `diffsynth/examples/wanvideo/model_training/train.py`
- `diffsynth/diffsynth/pipelines/wan_video.py`
- `diffsynth/diffsynth/models/wan_video_dit.py`
- `diffsynth/diffsynth/models/wan_video_vae.py`
- `diffsynth/diffsynth/configs/model_configs.py`

---

## 코드 근거가 되는 핵심 구현 파일

### diffsynth / Wan
- `diffsynth/examples/wanvideo/model_training/train.py`
- `diffsynth/diffsynth/core/data/unified_dataset.py`
- `diffsynth/diffsynth/core/data/operators.py`
- `diffsynth/diffsynth/pipelines/wan_video.py`
- `diffsynth/diffsynth/diffusion/loss.py`
- `diffsynth/diffsynth/models/wan_video_dit.py`
- `diffsynth/diffsynth/models/wan_video_vae.py`
- `diffsynth/diffsynth/configs/model_configs.py`

### FYC
- `FYC/train.py`
- `FYC/animatediff/data/dataset.py`
- `FYC/animatediff/utils/video_mask.py`
- `FYC/animatediff/pipelines/pipeline_animation_inference.py`

### UCPE
- `UCPE/src/camera_control.py`
- `UCPE/diffsynth/models/wan_video_dit.py`
- `UCPE/diffsynth/pipelines/wan_video_panshot.py`

---

## 이 계획에서 “그대로 유지할 것 / 바꿀 것 / 새로 만들 것”

### 그대로 유지할 것
- Wan2.1-T2V-1.3B의 `WanModel`, `DiTBlock`, FlowMatch scheduler backbone
- FYC의 anchor-target-relative-geometry 문제정의
- FYC의 round-wise / tile-wise / Gaussian overlap 아이디어
- UCPE의 `parallel branch inside DiTBlock` seam

### 바꿀 것
- stock T2V의 condition-less latent input path
- stock `prompt + input_video` baseline 위에 outpaint 전용 known/unknown conditioning path를 추가하는 방식
- FYC의 U-Net 9-channel concat 경로
- FYC의 SAM 의존 LE
- FYC의 tile post-step latent merge 방식

### 새로 만들 것
- OpenVid용 outpainting sample builder
- `condition_latents`, `condition_mask_latents`, `unknown_mask_latents`
- batch-aware token-wise timestep map
- `LayoutEncoderV1`, `RREEncoder`, `ParallelLayoutAttention`
- `FlowMatchOutpaintLoss`
- `WanVideoOutpaintPipeline`, `WanOutpaintTrainingModule`
- per-step tile prediction merge scheduler wrapper

---

## 가장 먼저 확인해야 하는 문장

이 MainPLAN은 “FYC를 Wan으로 복사하는 계획”이 아니다.

> **FYC가 잘 정의한 outpainting task contract를, Wan2.1-T2V-1.3B + custom LayoutAttn + masked latent conditioning 체계로 다시 세우는 설계도**

다음 문서들은 모두 이 한 문장을 구현 가능한 수준으로 풀어 쓴 것이다.

