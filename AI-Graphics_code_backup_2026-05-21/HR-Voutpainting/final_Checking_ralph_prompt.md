# Ralph Prompt — final_Checking (adapter-only checkpoint contract)

이 파일은 **바로 `$ralph`에 넣어 실행할 수 있는 최종 프롬프트**다.

## 먼저 확정된 사실
- **LoRA는 아니다.**
- 현재 학습 산출물은 **adapter-only checkpoint** 계약으로 다뤄야 한다.
- 현재 outpaint inference CLI는, 코드상 **finetuned adapter-only checkpoint를 직접 받는 명시적 로드 표면이 없을 가능성**이 높다.
- 따라서 이번 검증의 핵심은:
  1. 실제 학습 산출물 계약을 확인하고
  2. inference가 그것을 현재 **직접 지원하는지 / 구조적으로만 맞는지 / 현재는 unsupported인지**를 판별하고
  3. 그 결과를 **코드 수정 없이** 문서화하는 것이다.

---

## 그대로 넣을 `$ralph` 프롬프트

```text
$ralph --no-deslop 이번 작업의 목표는 core code를 수정하지 않고, 현재 outpaint train/infer 계약을 검증하고 이를 사람이 읽기 좋은 문서로 정리하는 것이다.

최종 산출물:
- /NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/final_Checking.md

매우 중요한 전제:
- LoRA는 절대 아니다.
- 현재 학습 산출물은 adapter-only checkpoint 계약으로 다뤄라.
- inference에서도 “Wan2.1 base model + adapter-only checkpoint” 관점에서 현재 계약을 검증하라.
- 단, 이것이 현재 코드상 직접 CLI로 지원되는지 여부는 검증 결과로 판정해야 하며, 검증되지 않은 내용을 사실처럼 적지 말라.
- direct CLI load path가 없다면 억지로 코드 수정하지 말고, 현재 gap을 명확히 기록하라.

절대 하지 말 것:
- model architecture 수정
- loss 수정
- checkpoint schema 수정
- train/infer core code 수정
- long training 시작
- large-canvas long inference 실행
- md 파일을 raw log dump처럼 쓰기
- 검증이 안 된 내용을 사실처럼 적기
- 테스트용 임시 코드/스크립트를 남기기

핵심 원칙:
1. 먼저 현재 학습 산출물이 adapter-only checkpoint라는 사실을 코드와 실제 checkpoint로 확인하라.
2. inference에서 Wan2.1 base + adapter-only checkpoint를 함께 쓰는 현재 계약이 무엇인지 검증하라.
3. 결과는 다음 셋 중 하나로 판정하라:
   - 현재 direct CLI 지원됨
   - 구조적으로는 호환되지만 현재 CLI wiring 없음
   - 현재 unsupported
4. direct CLI 지원이 없으면 억지로 코드 수정하지 말고 현재 gap을 final_Checking.md에 명확히 기록하라.
5. 기존 코드는 수정하지 말고, 필요하면 임시 외부 검증 스크립트만 만들고 사용 후 삭제하라.
6. 이전 계획 단계에서도 core code를 수정하지 않았다는 전제를 유지하고, 이번 작업에서도 문서화/검증만 수행하라.

작업 순서:

1. 현재 working tree 보호 확인
- core code 수정 없이 진행해야 하므로 시작할 때 git status를 기록하라.
- 이번 작업에서 수정 가능한 것은 다음뿐이다:
  - final_Checking.md
  - 필요시 임시 검증 스크립트/산출물 (단, 사용 후 삭제)
  - 필요시 planning/context md 파일
- 기존 train/infer/model/pipeline 코드는 수정하지 말라.

2. train 경로 정리 및 문서화
- 현재 train 경로에서 데이터가 어떻게 흘러가는지 정리하라:
  - dataset row
  - video decode
  - sample builder
  - anchor / target / mask / relative_position
  - VAE encode
  - DiT 입력
  - loss 계산
  - backward / optimizer step
- 실제 trainable module과 parameter group을 정리하라:
  - layout_attn
  - layout_alpha
  - layout_encoder
  - rre_encoder
  - 그 외 학습되는 것이 있는지
- 실제 저장 checkpoint schema를 확인하라:
  - 기본이 adapter-only checkpoint인지
  - 어떤 key들이 저장되는지
  - base DiT full state와 어떤 관계인지
- trainable parameter 수를 module별/총합으로 계산해서 final_Checking.md에 기록하라.

3. inference 경로 정리 및 문서화
- source decode부터 final output 저장까지 실제 흐름을 정리하라:
  - source video
  - prompt encode
  - Wan2.1 base model load
  - layout / anchor 경로
  - round schedule
  - tile prediction
  - merge / reclamp
  - final decode / save
- 현재 inference가 adapter-only checkpoint를 어떤 방식으로 직접/간접 로드하는지 확인하라.
- train 산출물을 inference에 직접 넣는 CLI 표면이 있는지 확인하라.

4. 학습 산출물 -> inference 사용 가능 여부 검증
- 이미 존재하는 짧은 smoke training checkpoint가 있으면 그것을 proxy finetuned artifact로 사용하라.
- adapter-only checkpoint가 실제로 어떤 key 구조를 가지는지 확인하라.
- 현재 inference가 Wan2.1 base와 함께 그 checkpoint를 직접 받을 수 있는지 검증하라.
- 중요:
  - core code는 수정하지 말 것
  - direct CLI 지원이 없으면 “현재 직접 지원하지 않음”이라고 명확히 적을 것
  - 가능하면 임시 외부 검증 스크립트로 load_state_dict 수준의 구조 호환성만 확인하고, 스크립트는 삭제할 것
- 이 단계의 목적은 현재 계약을 밝히는 것이지, 우회 패치를 만드는 것이 아니다.

5. 짧은 학습 테스트
- /NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/dataset/train.csv 를 사용하라.
- 목적은 실제로 train이 돌아가고, bounded step 동안 loss가 조금이라도 감소 경향을 보이는지 보는 것이다.
- long train 금지.
- 가장 안전한 bounded run으로 시작하라.
- 학습 runtime은 가능한 경우 .venv-accelerate-smoke 또는 현재 검증된 CUDA+accelerate 환경을 우선 사용하라.
- 필요하면 현재 서버의 GPU 8장까지 사용해도 되지만, 불안정하면 더 안전한 짧은 설정으로 즉시 낮춰라.
- 기록할 것:
  - 사용한 command
  - global_step 수
  - loss sequence
  - loss trend에 대한 짧은 해석
- convergence를 주장하지 말고 “short bounded trend observation”으로만 기록하라.

6. 추가 검증
- 내가 요청한 것 외에도 꼭 필요한 검증이 있으면 수행하되,
  - core code 수정 없이 가능해야 하고
  - 결과를 final_Checking.md에 짧고 읽기 좋게 정리하라.
- 특히 다음을 추가로 검증하라:
  - adapter-only checkpoint 명칭/계약 정확성
  - inference CLI가 그 산출물을 직접 받을 수 있는지 여부
  - 현재 권장 train command와 infer command가 실제 계약과 맞는지

7. final_Checking.md 작성 규칙
- 너무 긴 raw log dump 금지
- 섹션별로 정리:
  1) 목적
  2) 학습 경로 요약
  3) trainable module / parameter count
  4) 저장 checkpoint 구조
  5) inference 경로 요약
  6) adapter-only checkpoint의 inference 사용 가능 여부
  7) 짧은 학습 테스트 결과
  8) 최종 권장 train CLI
  9) 최종 권장 infer CLI
  10) 사람이 다음에 확인해야 할 항목
- 표와 bullet 위주로 가독성 있게 작성하라.

중단 규칙:
- core code를 수정해야만 검증이 가능한 상황이면 멈추고 그 이유를 final_Checking.md에 적어라.
- bounded training이 불안정하면 step을 줄여 1회만 재시도하고, 계속 실패하면 중단하고 원인을 적어라.
- adapter-only checkpoint가 inference에 직접 들어간다는 증거가 없으면 절대 그렇게 단정하지 말 것.

성공 기준:
- final_Checking.md가 깔끔하게 생성됨
- 학습 산출물의 실제 계약이 adapter-only checkpoint로 명확히 판별됨
- inference가 그 산출물을 직접 소비 가능한지 여부가 검증됨
- 짧은 학습 테스트 결과와 loss trend가 기록됨
- 내가 실제로 사용할 train CLI / infer CLI가 문서에 정리됨
```

---

## 메모
- 이 프롬프트는 **LoRA라는 잘못된 전제를 제거**하고, **adapter-only checkpoint 계약**으로 수정한 최종 버전이다.
- 핵심은 “직접 지원인지 / 구조적 호환성만 있는지 / 현재 unsupported인지”를 **코드 수정 없이 판정**하는 것이다.
