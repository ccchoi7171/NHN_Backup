# FYC 분석 가이드

이 디렉터리의 문서는 **Follow-Your-Canvas(FYC)의 핵심 구조를 이후 Wan 계열 DiT(diffsynth 기준)로 이식하기 위한 준비 자료**다.

이번에 새로 정리한 문서는 아래 4개다.

## 추천 읽기 순서

1. `FYC_10_TRAINING_INPUT_PREPARATION.md`
   - 비디오/캡션이 들어온 뒤 **학습용 세부 input이 어떻게 자동 생성되는지**
2. `FYC_20_LE_RRE_ARCHITECTURE.md`
   - FYC의 핵심 방법론인 **LE / RRE / layout attention 경로**
3. `FYC_30_INFERENCE_PIPELINE.md`
   - 실제 추론에서 **입력 비디오가 어떻게 확장(outpainting)되는지**
4. `FYC_90_WAN_DIT_LAYOUTATTN_INSERTION_POINTS.md`
   - 위 3개를 바탕으로 **Wan/diffsynth에서 정확히 어디에 LayoutAttn을 꽂아야 하는지**

## 문서별 질문

| 문서 | 답하는 질문 |
| --- | --- |
| `FYC_10_TRAINING_INPUT_PREPARATION.md` | “비디오와 캡션만 주면 학습용 anchor/target/mask/RRE/SAM input이 어디서 어떻게 생기나?” |
| `FYC_20_LE_RRE_ARCHITECTURE.md` | “LE와 RRE는 실제 코드에서 어떤 텐서를 받아 어떤 텐서를 만들고, 어디에 주입되나?” |
| `FYC_30_INFERENCE_PIPELINE.md` | “추론은 어떤 입력을 받아 어떤 round / tile / overlap 절차로 결과를 만드나?” |
| `FYC_90_WAN_DIT_LAYOUTATTN_INSERTION_POINTS.md` | “Wan/diffsynth에서 정확히 어느 파일/클래스/함수에 LayoutAttn을 넣어야 하나?” |

## 이번 분석에서 잡아둔 핵심 invariant

이건 이후 구조 변환에서도 최대한 보존해야 하는 FYC의 핵심 계약이다.

1. **학습 문제 정의**
   - full-resolution frame 전체를 직접 예측하는 게 아니라
   - **known source(anchor) + target window + mask** 조건에서 unknown 영역을 채우는 문제로 바꾼다.

2. **공간 관계 표현**
   - anchor-target 관계를 단순 crop 좌표가 아니라
   - **6D relative geometry tuple**로 요약한다.

3. **layout condition**
   - anchor의 dense feature를 그대로 쓰지 않고
   - **고정 길이 token bank**로 압축해서 attention 조건으로 사용한다.

4. **추론 전략**
   - 한 번에 큰 canvas를 생성하지 않고
   - **round-wise canvas growth + tile-wise multi-diffusion + overlap blending**으로 확장한다.

## 직접 봐야 하는 핵심 코드 파일

| 역할 | 파일 |
| --- | --- |
| 학습 엔트리 | `FYC/train.py` |
| 학습용 데이터셋 / temporal crop | `FYC/animatediff/data/dataset.py` |
| anchor-target-mask-RRE 기하 | `FYC/animatediff/utils/video_mask.py` |
| UNet 조건 주입 | `FYC/animatediff/models/unet.py` |
| layout token 압축 | `FYC/animatediff/models/resampler.py` |
| layout attention 분기 | `FYC/animatediff/models/attention.py` |
| 추론 엔트리 | `FYC/inference_outpainting-dir.py`, `FYC/inference_outpainting-dir-with-prompt.py` |
| 추론 본체 | `FYC/animatediff/pipelines/pipeline_animation_inference.py` |
| 추론 후처리 | `FYC/animatediff/utils/util.py` |

## Wan/diffsynth 쪽에서 반드시 같이 볼 seam

| 목적 | 파일 / 구간 |
| --- | --- |
| Wan DiT block 본체 | `diffsynth/diffsynth/models/wan_video_dit.py` |
| Wan inference/training 중앙 호출 경로 | `diffsynth/diffsynth/pipelines/wan_video.py` |
| Wan family model variant 설정 | `diffsynth/diffsynth/configs/model_configs.py` |

## UCPE에서 참고할 것은 제한적이다

UCPE는 이제 백본이나 직접 재사용 대상이 아니라,
아래 3개 아이디어만 참고하면 된다.

| 목적 | 파일 / 구간 |
| --- | --- |
| DiT block에 병렬 attention 분기 꽂는 패턴 | `UCPE/src/camera_control.py:12-77` |
| block 내부 self-attn seam 예시 | `UCPE/diffsynth/models/wan_video_dit.py:214-251` |
| 외부 조건 dict를 pipeline에서 block까지 운반하는 패턴 | `UCPE/diffsynth/pipelines/wan_video_panshot.py:820-963` |

## 짧은 결론

이 문서 묶음은 단순 요약이 아니라, 이후에 다음 작업을 하기 위한 **구조 보존용 레퍼런스**다.

- FYC 핵심을 U-Net 의존 코드와 분리해서 다시 이해하기
- Wan/diffsynth DiT에 layout condition을 정확한 seam으로 이식하기
- TI2V/T2V가 공통으로 쓰는 block insertion point를 기준으로 구조를 재설계하기
