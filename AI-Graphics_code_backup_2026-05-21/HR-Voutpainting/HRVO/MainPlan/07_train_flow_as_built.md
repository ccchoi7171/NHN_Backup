# HRVO Train Flow (As-Built)

> 이 문서는 **현재 구현된 train flow**를 코드 기준으로 정리한 as-built 문서다.
> 계획 의도나 이상형이 아니라, **지금 `HRVO/train.py`와 주변 모듈이 실제로 수행하는 순서**를 적는다.
> 수정 시에는 이 문서를 먼저 보고, 이후 관련 파일/함수를 바로 집어 수정하는 것을 목표로 한다.

---

## 0. 기준 파일

- Entry point: `HRVO/train.py`
- Launch script: `HRVO/scripts/train_8gpu_hrvo.sh`
- Dataset build: `HRVO/data/sample_builder.py`
- Sampling helpers:
  - `HRVO/data/anchor_sampler.py`
  - `HRVO/data/target_sampler.py`
  - `HRVO/data/mask_builder.py`
  - `HRVO/data/position_builder.py`
  - `HRVO/data/global_lf_builder.py`
- Model wrapper: `HRVO/models/wan_outpaint_model.py`
- Common constants/utilities: `HRVO/common.py`

---

## 1. 현재 train의 최상위 구조

현재 train은 아래 순서로 동작한다.

1. CLI arg 파싱
2. distributed/DDP 초기화
3. seed 설정
4. output dir / train config 저장
5. pretrained Wan pipe 로드
6. CAA adapter config 생성 후 `HRVOWanOutpaintModel` 구성
7. frozen/trainable parameter scope 저장
8. CSV 기반 dataset / dataloader 구성
9. optimizer 생성 및 optional checkpoint resume
10. batch 반복 학습
11. step 1 preview 저장
12. 주기적 checkpoint 저장
13. 종료 시 final checkpoint 저장

즉, 현재 구조는 **Wan 본체 + HRVO adapter-only 학습**이다.

---

## 2. launcher 기준 실행 구조

실행 스크립트:

- `HRVO/scripts/train_8gpu_hrvo.sh`

실행 방식:

```bash
python -m torch.distributed.run --standalone --nproc_per_node=8 -m HRVO.train ...
```

기본 환경 변수:

- `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7`
- `PYTHONPATH=$ROOT/diffsynth:${PYTHONPATH:-}`
- `TOKENIZERS_PARALLELISM=false`
- `PRETRAINED_WAN_PATH=$ROOT/HRVO/checkpoints/Wan-AI/Wan2.1-T2V-1.3B`
- `TRAIN_CSV=$ROOT/dataset/train.csv`
- `VAL_CSV=$ROOT/dataset/validation.csv`
- `DATASET_BASE_PATH=$ROOT`
- `OUTPUT_DIR=$ROOT/output/hrvo_train`

중요:

- train launcher는 **항상 8GPU torch.distributed.run** 기준이다.
- single GPU smoke는 별도 수동 커맨드로도 가능하지만, 공식 launcher는 8GPU 기준이다.

---

## 3. CLI argument 실제 사용 현황

`HRVO/train.py`에서 받는 주요 args와 현재 실제 사용 여부는 아래와 같다.

### 실제로 사용되는 것

- `--train_csv`: train dataset CSV 경로
- `--val_csv`: 현재 dataset 객체는 만들지만 **학습 루프에서는 사용하지 않음**
- `--dataset_base_path`: 상대 video path 해석용
- `--pretrained_wan_path`: Wan/T5/VAE 로드 경로
- `--output_dir`: 로그/preview/checkpoint 저장 경로
- `--batch_size`
- `--num_workers`
- `--lr`
- `--max_steps`
- `--save_interval`
- `--resume_from_checkpoint`
- `--canvas_layers`: CAA 삽입 block index
- `--lf_mode`: dataset의 LF builder mode
- `--prompt_dropout`: caption dropout 비율
- `--num_frames`: dataset frame 길이
- `--target_fps`: preview video 저장 fps
- `--seed`
- `--attention_inner_dim`
- `--attention_num_heads`
- `--condition_temporal_tokens`
- `--condition_spatial_tokens`
- `--gamma_anchor`
- `--gamma_lf`
- `--use_gradient_checkpointing`
- `--use_gradient_checkpointing_offload`
- `--limit_train_samples`
- `--limit_val_samples`

### 현재 parser에는 있으나 사실상 미사용/부분 사용인 것

- `--use_wandb`: 현재 wandb init/logging 없음
- `--wandb_project`: 현재 미사용
- `--wandb_run_name`: 현재 미사용
- `--val_csv`, `--limit_val_samples`: val dataset 객체는 만들지만 validation loop 없음

즉 현재 train은 **train-only loop + preview + checkpoint** 구조다.

---

## 4. distributed / device 초기화

관련 함수:

- `setup_distributed()`
- `cleanup_distributed()`
- `is_dist()`
- `is_rank0()`

현재 구현:

- `RANK`, `WORLD_SIZE`가 있으면 NCCL init
- `LOCAL_RANK`를 읽어 `torch.cuda.set_device(local_rank)`
- DDP 사용 시 옵션:
  - `broadcast_buffers=False`
  - `find_unused_parameters=False`
  - `init_sync=False`
  - `static_graph=True`

주의점:

- 현재 DDP는 **adapter-only trainable parameter 구조**를 전제로 안정화되어 있다.
- 여기서 block별 trainable set을 바꾸면 DDP 정적 그래프 가정과 충돌할 수 있으므로 수정 시 재검증 필요.

---

## 5. pretrained Wan pipe 로드 방식

관련 함수:

- `resolve_tokenizer_root()`
- `load_wan_pipe()`

현재 로드 파일:

- `diffusion_pytorch_model.safetensors`
- `models_t5_umt5-xxl-enc-bf16.pth`
- `Wan2.1_VAE.pth`
- tokenizer root: `google/umt5-xxl`

tokenizer root 우선순위:

1. `<pretrained_wan_path>/google/umt5-xxl`
2. `repo_root/models/Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl`

즉 HRVO 내부 checkpoint를 우선 쓰되, tokenizer는 repo 공용 fallback도 허용한다.

---

## 6. model 구성 방식

관련 함수:

- `make_model_config()`
- `HRVOWanOutpaintModel(...)`
- `collect_frozen_vs_trainable(...)`

현재 구조:

- base model: `pipe.dit`
- wrapper: `HRVOWanOutpaintModel(base_model=pipe.dit, config=model_config)`
- `canvas_layers`에 해당하는 Wan transformer block들에 CAA adapter 계열이 들어간다.

현재 config에 반영되는 항목:

- `canvas_layers`
- `condition_temporal_tokens`
- `condition_spatial_tokens`
- `attention_inner_dim`
- `attention_num_heads`
- `gamma_anchor`
- `gamma_lf`
- `use_norm_ca=True` 고정

출력 artifact:

- `train_config.json`
- `parameter_scope.json`

`parameter_scope.json`은 어떤 파라미터가 frozen인지 / trainable인지 확인하는 근거 파일이다.

---

## 7. dataset가 실제로 batch를 만드는 방식

관련 파일:

- `HRVO/data/sample_builder.py`

### 7.1 CSV row 해석

CSV row에서 읽는 값:

- video path: `video_path` 또는 `video`
- caption: `caption` 또는 `prompt`

caption이 비어 있으면:

- 우선 video와 같은 stem의 `.txt`를 읽어서 caption으로 사용한다.
- `.txt`가 없거나 비어 있으면 최종적으로 기본 fallback prompt
  - `"A coherent natural video continuation around the visible center patch."`
  를 사용한다.

### 7.2 video 로딩

- `read_video_tensor(video_path, num_frames=self.num_frames)`
- 이후 `pad_video_to_canvas(video, CANVAS_HW)`

중요 caveat:

- `read_video_tensor(...)`는 긴 비디오를 전부 쓰는 것이 아니라, `start_frame`이 따로 주어지지 않으면 **랜덤 시작점에서 연속 `num_frames` window**를 뽑는다.
- `pad_video_to_canvas(...)`는 generic resize가 아니다.
  - width는 이미 `1920`이어야 하며, 다르면 에러가 난다.
  - height가 `1088`보다 크면 **중앙 crop**한다.
  - height가 `1088`보다 작으면 위/아래로 **replicate padding**한다.

즉 train input video는 단순히 resize되는 것이 아니라, **랜덤 temporal window 추출 후 `1920` width를 유지한 채 `1088` height에 맞춰 crop/pad 제약을 받는다.**

### 7.3 SampleBuilder 내부 동작

`SampleBuilder.build(...)` 순서:

1. `AnchorSampler.sample()`로 anchor rect 샘플링
2. `TargetSampler.sample(anchor_rect)`로 target rect 샘플링
3. `MaskBuilder.build(target_rect, anchor_rect, ...)`
4. `PositionBuilder.build(target_rect, anchor_rect, target_rect)`
5. `GlobalLFBuilder.build(canvas_video, target_rect, mode=self.lf_mode)`
6. target/anchor crop 추출
7. anchor full mask 생성 후 anchor crop mask 추출
8. meta 구성
9. dict 반환

현재 batch에 포함되는 핵심 tensor:

- `target_video`
- `anchor_video`
- `anchor_mask_video`
- `global_lf_video`
- `global_lf_crop_video`
- `known_mask_video`
- `unknown_mask_video`
- `target_pos`
- `anchor_pos`
- `global_lf_pos`
- `relative_position`
- `anchor_relative_position`
- `lf_relative_position`

### 7.4 collate 특징

`collate_variable_batch()`는 일부 key만 stack한다.

stack되는 것:

- `target_video`
- `global_lf_crop_video`
- `known_mask_video`
- `unknown_mask_video`
- `target_pos`
- `anchor_pos`
- `global_lf_pos`
- `relative_position`
- `anchor_relative_position`
- `lf_relative_position`

stack되지 않고 list로 유지되는 것:

- `anchor_video`
- `anchor_mask_video`
- `global_lf_video`
- `caption`
- `meta`

즉 current train loop는 **anchor branch만 variable-like list 처리**를 유지하고 있다.

---

## 8. train step 실제 계산 순서

학습 루프 본체는 `while global_step < args.max_steps:` 내부다.

현재 한 step의 실제 순서는 아래와 같다.

### 8.1 batch 텐서 이동

- `target_video` -> device/dtype
- `global_lf_crop_video` -> device/dtype
- `known_mask_video` -> float32
- `unknown_mask_video` -> float32
- `anchor_video`는 list of tensor로 개별 이동

### 8.2 prompt encoding

`encode_prompts(...)`에서 각 caption마다:

- `prompt_dropout` 확률로 빈 문자열로 바꿈
- tokenizer 수행
- text encoder 수행
- padding 이후 부분 zero-out

즉 현재는 **caption dropout이 text conditioning 차단 수단**이다.

### 8.3 VAE encode

`torch.no_grad()` 아래서:

- `target_video -> target_latent`
- `lf_video -> lf_latent`
- 각 `anchor_video[i] -> anchor_latent[i]`

anchor는 list encode 후 batch dim으로 다시 묶는다.

### 8.4 latent mask 구성

- `binary_mask_latent`: known mask를 latent 해상도로 nearest downsample
- `unknown_mask_latent`: unknown mask를 latent 해상도로 nearest downsample
- `masked_target_latent = target_latent * binary_mask_latent`

즉 현재 model에 들어가는 masked target은 **known region만 남겨진 latent**다.

### 8.5 diffusion timestep / noise 구성

- scheduler timesteps 전체 중 임의 timestep 1개 샘플
- `noise = torch.randn_like(target_latent)`
- `noisy_target_latent = pipe.scheduler.add_noise(target_latent, noise, timestep)`

### 8.6 model forward

입력:

- `noisy_target_latent`
- `masked_target_latent`
- `binary_mask_latent`
- `anchor_latent`
- `global_lf_latent`
- `context`
- `timestep`
- `target_pos`
- `anchor_pos`
- `global_lf_pos`
- `anchor_relative_position`
- `lf_relative_position`
- gradient checkpointing flags

### 8.7 loss

현재 loss는:

1. `training_target = pipe.scheduler.training_target(target_latent, noise, timestep)`
2. `(noise_pred - training_target)^2`
3. 여기에 `unknown_mask_latent`만 곱함
4. unknown mask 영역 합으로 normalize
5. channel 수 반영
6. scheduler training weight 곱함

즉 현재 objective는 **unknown region only masked MSE**다.

---

## 9. optimizer / backward

현재 optimizer:

- `AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr)`

step 순서:

1. `optimizer.zero_grad(set_to_none=True)`
2. cuda이면 bf16 autocast
3. forward/loss
4. `loss.backward()`
5. `optimizer.step()`
6. `global_step += 1`

주의:

- grad clip 없음
- scaler 없음
- bf16 autocast는 쓰지만 fp16 scaler 구조는 없음

---

## 10. logging / preview / checkpoint

### 10.1 train log

rank0에서 `train_log.jsonl`에 기록:

- `step`
- `loss`
- `timestep`
- `gamma_anchor`
- `gamma_lf`

여기서 `gamma_anchor`, `gamma_lf`는 첫 번째 canvas layer block의 gate 값을 읽는다.

### 10.2 step 1 preview

`global_step == 1`일 때 rank0에서 저장:

- `validation_preview/step0001_inputs_target.mp4`
- `validation_preview/step0001_inputs_lf.mp4`
- `validation_preview/step0001_inputs_anchor.mp4`
- `validation_preview/step0001_inputs_meta.json`
- `validation_preview/step0001_prediction.mp4`

preview prediction은 현재 step의 `noise_pred`를 scheduler로 한 번 final 쪽으로 보낸 latent를 decode해서 만든다.

즉 현재 preview는 full validation이 아니라 **1-step qualitative sanity preview**다.

### 10.3 checkpoint

저장 파일:

- `checkpoint-global-step-{step}.pt`

포함 내용:

- `global_step`
- `args`
- `model_config`
- `model_state` (trainable state만)
- `optimizer`

resume 시 복구하는 것:

- adapter trainable state
- optimizer state
- global step

즉 현재 checkpoint는 **full Wan weight dump가 아니라 adapter-focused checkpoint**다.

---

## 11. 현재 산출물 구조

train output dir 내부의 핵심 산출물:

- `train_config.json`
- `parameter_scope.json`
- `train_log.jsonl`
- `validation_preview/`
- `checkpoint-global-step-*.pt`

대표 smoke 산출물 예:

- `output/hrvo_train_smoke_1gpu_step1/checkpoint-global-step-1.pt`
- `output/hrvo_train_resume_smoke_1gpu/checkpoint-global-step-2.pt`
- `output/hrvo_train_smoke_8gpu_step1_nf17/checkpoint-global-step-1.pt`

---

## 12. 현재 구현에서 중요한 고정/하드코딩 포인트

1. train은 val loop가 없다.
2. wandb arg는 있으나 실제 연결이 없다.
3. loss는 unknown region masked MSE only다.
4. tokenizer root는 HRVO 내부 우선, repo 공용 fallback 허용이다.
5. `use_norm_ca=True`는 현재 config에서 고정이다.
6. preview는 step1 1회 qualitative 출력만 있다.
7. batch 내 anchor는 list로 다뤄진다.
8. dataset video는 먼저 읽고 `1088x1920` canvas로 패딩된다.

이 지점들은 사용자가 수정 요구를 걸 가능성이 높은 지점이다.

---

## 13. 수정 포인트 빠른 맵

### A. sampling 방향을 바꾸고 싶을 때

- `HRVO/data/anchor_sampler.py`
- `HRVO/data/target_sampler.py`
- `HRVO/data/mask_builder.py`
- `HRVO/data/position_builder.py`
- `HRVO/data/sample_builder.py`

### B. LF 생성 정책을 바꾸고 싶을 때

- `HRVO/data/global_lf_builder.py`
- `HRVO/data/sample_builder.py`
- train arg 기본값: `HRVO/train.py`

### C. loss/objective를 바꾸고 싶을 때

- `HRVO/train.py` 학습 루프 내부
- 현재 위치: `training_target`, `masked_sq_error`, `denom`, `training_weight` 계산부

### D. conditioning 구성을 바꾸고 싶을 때

- `HRVO/models/wan_outpaint_model.py`
- `HRVO/models/visual_condition_attention.py`
- `HRVO/models/anchor_attention.py`
- `HRVO/models/global_lf_attention.py`
- `HRVO/models/condition_encoders.py`
- `HRVO/train.py`의 model forward input 구성부

### E. logging / preview / validation을 늘리고 싶을 때

- `HRVO/train.py`

### F. checkpoint 범위를 바꾸고 싶을 때

- `HRVO/train.py`
- `HRVO/models/wan_outpaint_model.py`의 state dict 관련 함수

---

## 14. 현재 구현 기준 known gap

현재 as-built 기준으로 아직 없는 것:

- validation step/metric loop
- wandb logging
- grad clipping
- EMA
- LR scheduler
- mixed precision scaler 기반 관리
- richer preview/ablation logging

이것들은 “버그”가 아니라, **현재 구현 범위에 없는 것**으로 보는 편이 정확하다.

---

## 15. 현재 구현과 맞는 검증 흔적

이미 확인된 train 관련 검증:

- unit tests: `pytest -q HRVO/tests/test_data_contracts.py HRVO/tests/test_model_contracts.py`
- launcher syntax: `bash -n HRVO/scripts/train_8gpu_hrvo.sh`
- import/help check: `python -m HRVO.train --help`
- smoke outputs:
  - `output/hrvo_train_smoke_1gpu_step1/checkpoint-global-step-1.pt`
  - `output/hrvo_train_resume_smoke_1gpu/checkpoint-global-step-2.pt`
  - `output/hrvo_train_smoke_8gpu_step1_nf17/checkpoint-global-step-1.pt`

---

## 16. 한 줄 요약

현재 HRVO train flow는 **CSV video -> canvas-aligned sample build -> Wan VAE latent 변환 -> CAA adapter forward -> unknown-region masked diffusion loss -> preview/checkpoint 저장**의 구조다.
