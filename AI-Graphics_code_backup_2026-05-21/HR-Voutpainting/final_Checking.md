# final_Checking

## 1) 목적
- 이 문서는 **현재 outpaint train / infer 계약을 코드 수정 없이 검증한 결과**를 정리한다.
- 매우 중요한 사실:
  - 현재 학습 산출물은 **adapter-only checkpoint** 계약이다.
- 이번 점검 범위:
  - 학습 데이터 흐름과 학습 대상 파라미터 확인
  - 저장 checkpoint 구조 확인
  - inference 경로 확인
  - **Wan2.1 base + adapter-only checkpoint**가 현재 inference에서 어떻게 취급되는지 판정
  - bounded short training으로 실제 loss 동작 관찰
  - 현재 실제로 쓸 수 있는 train / infer CLI 정리

### 작업 제약
- core code 수정 금지
- model architecture / loss / checkpoint schema 수정 금지
- long training 금지
- large-canvas long inference 금지

### working tree 메모
- repo root(`HR-Voutpainting/`)는 git root가 아니고, 실제 git 관리는 `diffsynth/` 하위에서 이뤄진다.
- 이번 점검 시작 시점에도 `diffsynth/` working tree는 이미 dirty 상태였다.
- 이번 작업에서는 **core code를 수정하지 않고** 문서화/검증만 수행했다.

---

## 2) 학습 경로 요약
현재 학습 엔트리포인트는 아래다.
- `diffsynth/examples/wanvideo_outpaint/model_training/train.py`

실제 주요 흐름:
1. `dataset/train.csv`에서 row 샘플링
2. `ffprobe` / `ffmpeg`로 contiguous clip decode
3. `pipe.sample_builder.build(...)`로 학습 샘플 구성
   - working clip
   - anchor window
   - target window (`512x512`)
   - overlap
   - `condition_mask`
   - `loss_mask`
   - `relative_position`
4. `pipe.condition_builder.build(...)`로 condition latent / mask latent 생성
5. `pipe.encode_prompt(...)`로 prompt conditioning 생성
6. 학습 payload 구성
   - `input_latents`
   - `condition_latents`
   - `condition_mask_tokens`
   - `unknown_mask_latents`
   - `anchor_video`
   - `relative_position`
   - text conditioning
7. `OutpaintTrainModule.forward(...)`
   - 내부에서 `pipe.compute_training_loss(**batch)` 호출
8. `compute_training_loss(...)`
   - 필요 시 `layout_dit_input` 자동 생성
   - `layout_encoder(anchor_video, vae_encoder=pipe.vae)`
   - `rre_encoder(relative_position)`
   - DiT forward
   - loss 계산
9. `accelerate.Accelerator` 기반 backward / optimizer step
10. adapter-only checkpoint 저장

### 학습 중 실제 고정 계약
- `sample_size`: 기본 working clip `1440x2560`
- `target_size`: `512x512`
- coverage resize는 제거됨
- `final_working_size_hw == sample_size`
- layout conditioning 경로:
  - `anchor_video -> layout_encoder -> layout tokens`
  - `relative_position -> rre_encoder -> position embedding`

### 학습 smoke에서 실제 확인된 tensor 예
- `input_latents_shape = [16, 21, 64, 64]`
- `condition_latents_shape = [16, 21, 64, 64]`
- `condition_mask_latents_shape = [1, 21, 64, 64]`
- `unknown_mask_latents_shape = [1, 21, 64, 64]`
- `condition_mask_tokens_shape = [21504]`

---

## 3) trainable module / parameter count
기본 outpaint 학습 패턴:
- `layout_attn`
- `layout_alpha`
- `layout_encoder`
- `rre_encoder`

실제 short train summary 기준:
- `matched_param_count = 429`
- `trainable_params = 308,791,630`
- `total_params = 1,727,788,430`

### 모듈별 trainable parameter 수
| module | trainable params |
|---|---:|
| `layout_attn` | 283,484,160 |
| `layout_alpha` | 30 |
| `layout_encoder` | 18,997,040 |
| `rre_encoder` | 6,310,400 |
| **total** | **308,791,630** |

### 해석
- 기본 Wan2.1 DiT 전체를 full finetune하는 구조가 아니다.
- DiT 내부에서는 **layout branch 관련 파라미터만** 학습한다.
- 별도로 `layout_encoder`, `rre_encoder`가 학습된다.
- `layout_alpha`는 각 DiT block에 하나씩 붙는 scalar gate 역할이다.
- 현재 Wan DiT는 30-layer 구성이고, 저장 key도 `blocks.0.* ... blocks.29.*` 패턴으로 관찰된다.

---

## 4) 저장 checkpoint 구조
실제 확인한 checkpoint:
- `outputs/final_checking/train_bounded_12step/checkpoint-final.pt`

### top-level keys
- `checkpoint_format`
- `config`
- `dit_adapters`
- `dit_full`
- `global_step`
- `layout_encoder`
- `micro_step`
- `optimizer`
- `rre_encoder`

### 실제 판정
- `checkpoint_format = "adapter_only"`
- `dit_full = None`
- `dit_adapters` 존재
- `layout_encoder` state 별도 저장
- `rre_encoder` state 별도 저장

### key 규모
| field | count |
|---|---:|
| `dit_adapters` keys | 390 |
| `layout_encoder` keys | 33 |
| `rre_encoder` keys | 6 |

### adapter key 예시
- `blocks.0.layout_alpha`
- `blocks.0.layout_attn.q.weight`
- `blocks.0.layout_attn.q.bias`
- `blocks.0.layout_attn.k.weight`
- `blocks.0.layout_attn.k.bias`
- `blocks.0.layout_attn.v.weight`
- `blocks.0.layout_attn.v.bias`
- `blocks.0.layout_attn.o.weight`

### 결론
현재 학습 산출물은:
- **base Wan2.1 전체 state dict가 아니라**
- **DiT의 layout adapter subset + layout/rre encoder state**를 묶은
- **adapter-only checkpoint**이다.

---

## 5) inference 경로 요약
현재 inference 엔트리포인트는 아래다.
- `diffsynth/examples/wanvideo_outpaint/inference/infer.py`

실제 주요 흐름:
1. `source_video` decode
2. prompt encode
3. `WanVideoOutpaintPipeline.from_pretrained(...)`
   - repo-local Wan2.1 base bundle 로드
4. round schedule 계산
5. round 시작 시 anchor/layout 경로 실행
   - source 또는 이전 round 결과를 canvas에 배치
   - anchor crop 추출
   - `layout_encoder(anchor_video, vae_encoder=pipe.vae)`
   - `rre_encoder(relative_position)`
6. tile window 생성
7. tile별 `pipe.predict_noise(...)`
8. latent merge
9. known region reclamp
10. final decode / mp4 save / summary json save

### 실제 fresh infer smoke 결과
산출물:
- `outputs/final_checking/infer_smoke_768/output.mp4`
- `outputs/final_checking/infer_smoke_768/output.mp4.json`
- `outputs/final_checking/infer_smoke_768/debug/round_00/round_meta.json`

핵심 요약:
- `world_size = 1`
- round 1개
- `canvas_size_hw = [768, 768]`
- `tile_count_total = 4`
- `tile_count_used = 4`
- `layout_tokens_shape = [1, 64, 1536]`
- source fit meta:
  - input source `512x512`
  - canvas `768x768`
  - 중앙 배치 window: `top=128, left=128, h=512, w=512`

### inference 품질 관점 메모
- pipeline 자체는 정상 동작함
- layout token 생성 / merge / reclamp / save까지 모두 확인됨
- 다만 이것은 **pipeline sanity / engineering baseline** 검증이지, 긴 학습 후 최종 품질을 보장하는 문서는 아니다.

---

## 6) adapter-only checkpoint의 inference 사용 가능 여부
이 항목이 이번 점검의 핵심이다.

### 판정
**구조적으로는 호환되지만 현재 CLI wiring 없음**

즉 아래 셋 중 분류하면:
- `현재 direct CLI 지원됨` → **아님**
- `구조적으로는 호환되지만 현재 CLI wiring 없음` → **맞음**
- `현재 unsupported` → 완전 unsupported라고 단정하진 않음

### direct CLI 지원 여부
현재 `infer.py` CLI에는 아래 표면만 있다.
- `--model_id`
- `--model_path`
- `--tokenizer_path`
- canvas / tile / runtime 관련 옵션

**없는 것**
- `--checkpoint`
- `--adapter_checkpoint`
- `--finetuned_checkpoint`
- adapter-only checkpoint를 직접 로드하는 명시적 CLI 인자

따라서 현재 상태에서:
> **`infer.py`를 CLI로 그냥 실행해서, base Wan2.1 + 학습된 adapter-only checkpoint를 함께 읽게 하는 direct path는 없다.**

### 구조적/manual compatibility 검증
실제 smoke checkpoint를 proxy finetuned artifact로 사용해, 코드 수정 없이 외부 검증으로 `load_state_dict` 호환성만 확인했다.

검증 결과:
- `pipe.dit.load_state_dict(ckpt['dit_adapters'], strict=False)`
  - `unexpected_keys_count = 0`
  - `missing_keys_count = 825`
- `pipe.layout_encoder.load_state_dict(ckpt['layout_encoder'], strict=False)`
  - `missing = 0`, `unexpected = 0`
- `pipe.rre_encoder.load_state_dict(ckpt['rre_encoder'], strict=False)`
  - `missing = 0`, `unexpected = 0`

### 해석
- `dit_adapters`는 **full DiT 전체가 아니라 subset**이기 때문에 `strict=False` load 시 base-model key들이 missing으로 많이 뜨는 것이 정상이다.
- 중요한 점은:
  - adapter keys에 **unexpected key가 없고**
  - `layout_encoder`, `rre_encoder`는 **정확히 맞는다**는 것이다.

즉:
> **학습 산출물은 현재 runtime-created module 구조와 state-dict 수준에서 호환된다.**

하지만 동시에:
> **그 호환성을 현재 `infer.py` CLI가 자동으로 연결해 주지는 않는다.**

### 최종 문장
현재 inference 계약은 다음과 같이 정리하는 것이 가장 정확하다.
- **base Wan2.1만으로 direct CLI inference는 가능하다.**
- **adapter-only checkpoint는 구조적으로 load 가능해 보인다.**
- **하지만 현재 `infer.py`에는 그 checkpoint를 direct CLI로 연결하는 wiring이 없다.**

---

## 7) 짧은 학습 테스트 결과
실행 데이터:
- `dataset/train.csv`

실행 환경:
- Python: `/NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/miniforge3/envs/ucpe/bin/python`
- GPU: single GPU bounded run
- `world_size = 1`
- `batch_size = 1`
- `max_train_steps = 12`
- `validation_every = 0`
- `save_every = 12`
- `use_gradient_checkpointing`
- `vae_tiled`
- repo-local model bundle 사용

산출물:
- `outputs/final_checking/train_bounded_12step/metrics.jsonl`
- `outputs/final_checking/train_bounded_12step/train_summary.json`
- `outputs/final_checking/train_bounded_12step/checkpoint-global-step-12.pt`
- `outputs/final_checking/train_bounded_12step/checkpoint-final.pt`

### 사용 command
```bash
cd /NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/diffsynth
CUDA_VISIBLE_DEVICES=0 /NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/miniforge3/envs/ucpe/bin/python \
  examples/wanvideo_outpaint/model_training/train.py \
  --dataset_metadata_path ../dataset/train.csv \
  --output_dir ../outputs/final_checking/train_bounded_12step \
  --device cuda \
  --torch_dtype bf16 \
  --batch_size 1 \
  --max_train_steps 12 \
  --validation_every 0 \
  --save_every 12 \
  --use_gradient_checkpointing \
  --vae_tiled
```

### loss sequence
| step | loss |
|---:|---:|
| 1 | 0.027379 |
| 2 | 0.107039 |
| 3 | 0.023435 |
| 4 | 0.071341 |
| 5 | 0.028234 |
| 6 | 0.109566 |
| 7 | 0.020436 |
| 8 | 0.242673 |
| 9 | 0.101192 |
| 10 | 0.070680 |
| 11 | 0.077848 |
| 12 | 0.092973 |

### bounded trend observation
- 이 12-step run은 **정상적으로 끝났고 checkpoint도 저장되었다.**
- 하지만 loss는 **noise가 크고 non-monotonic**하다.
- 즉 이 결과만으로 “loss가 꾸준히 내려간다”고 주장할 수는 없다.
- 다만 다음은 확인된다:
  - train loop 자체는 돈다
  - backward / optimizer step / checkpoint 저장이 정상이다
  - short bounded run에서 **NaN/즉시 발산 없이** 학습 경로는 동작한다

### 이 결과를 어떻게 읽어야 하나
- **convergence proof가 아니라 short smoke / short bounded trend observation**이다.
- loss 감소 경향을 보고 싶다면, 이후에는 W&B 등으로 더 긴 구간을 추적해야 한다.

---

## 8) 최종 권장 train CLI
현재 계약과 가장 맞는 기본 train command:

```bash
cd /NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/diffsynth
CUDA_VISIBLE_DEVICES=0 /NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/miniforge3/envs/ucpe/bin/python \
  examples/wanvideo_outpaint/model_training/train.py \
  --dataset_metadata_path ../dataset/train.csv \
  --output_dir ../outputs/train_run \
  --device cuda \
  --torch_dtype bf16 \
  --batch_size 1 \
  --max_train_steps 100 \
  --validation_every 25 \
  --validation_num_samples 4 \
  --save_every 50 \
  --use_gradient_checkpointing \
  --vae_tiled
```

### 메모
- repo-local model bundle이 이미 설정되어 있으므로, 현재는 `--model_path` / `--tokenizer_path`를 생략해도 된다.
- 기본 저장 형식은 **adapter-only checkpoint**다.
- multi-GPU long training은 별도 안정성 검증 후 진행하는 것이 안전하다.

---

## 9) 최종 권장 infer CLI

### 9-A. 현재 direct CLI로 **지원되는** infer command (base Wan2.1 + current outpaint pipeline)
```bash
cd /NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/Stereoscopic/repos/HR-Voutpainting/diffsynth
CUDA_VISIBLE_DEVICES=0 /NHNHOME/WORKSPACE/0526040032_A/AI-Graphics/miniforge3/envs/ucpe/bin/python \
  examples/wanvideo_outpaint/inference/infer.py \
  --source_video ../outputs/preflight/reference_512/train_row0000_seed7/fyc_target_window_512x512.mp4 \
  --prompt "<your prompt>" \
  --output_path ../outputs/infer_run/output.mp4 \
  --debug_dir ../outputs/infer_run/debug \
  --device cuda \
  --torch_dtype bf16 \
  --num_frames 81 \
  --final_canvas_size 768x768 \
  --tile_size 512 512 \
  --overlap 128 \
  --tile_batch_size 1 \
  --num_inference_steps 2 \
  --cfg_scale 1.0 \
  --vae_tiled
```

### 9-B. base Wan2.1 + **학습된 adapter-only checkpoint를 함께 쓰는 direct CLI**
**현재는 권장할 수 있는 direct CLI가 없다.**

이유:
- checkpoint 자체는 구조적으로 호환된다.
- 하지만 현재 `infer.py`에 adapter-only checkpoint를 직접 읽는 CLI wiring이 없다.

즉 현재 상태에서는 아래와 같이 쓰는 것을 문서로만 정리할 수 있다.
- **지원 상태 판정**: `구조적으로는 호환되지만 현재 CLI wiring 없음`
- 따라서 **현재 이 목적의 공식 infer CLI는 없음**

---

## 10) 사람이 다음에 확인해야 할 항목
1. **adapter-only checkpoint를 inference에 직접 적용할 공식 경로가 필요한지 결정**
   - 필요하면 이후 별도 작업에서 CLI / runtime wiring을 설계해야 한다.
   - 이 문서의 범위에서는 **코드 수정 없이 unsupported/direct-gap을 판정**하는 데서 멈춘다.

2. **loss trend는 더 긴 구간으로 다시 봐야 함**
   - 이번 12-step run은 정상 동작 증명에는 충분하지만,
   - 학습이 실제로 안정적으로 개선되는지는 더 긴 추적이 필요하다.

3. **W&B 등 logging 부착 전 기준점으로 이 문서를 사용할 수 있음**
   - 현재 contract는 명확하다:
     - 학습 산출물 = adapter-only checkpoint
     - inference base path = 지원됨
     - finetuned adapter-only direct CLI inference = 현재 wiring 없음

4. **inference 품질과 계약을 혼동하지 말 것**
   - 현재는 pipeline contract / runtime compatibility를 검증한 것이다.
   - 최종 시각 품질 평가는 학습 진행 후 별도 기준으로 봐야 한다.

---

## 최종 요약
- **LoRA는 아니다.**
- 현재 학습 산출물은 **adapter-only checkpoint**다.
- train은 실제로 bounded short run에서 정상 동작하고 checkpoint를 저장한다.
- inference는 base Wan2.1 기준으로 정상 동작한다.
- **adapter-only checkpoint는 구조적으로는 inference runtime module과 호환되지만, 현재 `infer.py`에는 이를 direct CLI로 연결하는 공식 표면이 없다.**
- 따라서 현재 가장 정확한 판정은:
  - **“구조적으로는 호환되지만 현재 CLI wiring 없음”** 이다.
