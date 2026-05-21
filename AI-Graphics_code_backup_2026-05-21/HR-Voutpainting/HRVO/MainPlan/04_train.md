# 04 Train

## 목적
이 문서는 Ralph가 `train.py`와 학습 경로를 구현할 때 따라야 하는 **training design + acceptance criteria**다.

## 학습 목표
- backbone Wan2.1은 최대한 stock contract를 유지한다.
- 학습은 **adapter-only** 중심으로 간다.
- 핵심은 Anchor-Attn / Global-LF-Attn이 target unknown region 복원에 실제로 기여하게 만드는 것이다.

## training high-level flow

```text
dataset csv/video
→ sample_builder
→ target/anchor/LF/mask/position 생성
→ target GT latent encode
→ noisy_target_latent 생성
→ masked_target_latent + binary_mask_latent 준비
→ anchor/LF condition encoder
→ Wan2.1 + CAA forward
→ unknown-region masked diffusion loss
→ checkpoint / validation / logging
```

## main DiT stream input 고정
main stream에는 다음 3개가 들어간다.
1. `noisy_target_latent`
2. `masked_target_latent`
3. `binary_mask_latent`

주의:
- 이 3개는 main latent input contract이다.
- attention query는 raw concat 결과가 아니라 block 내부 hidden token이다.

## condition path
### Anchor path
- `anchor_video -> Wan VAE encode -> anchor latent -> projection/resampler -> anchor_tokens`
- SAM 사용 금지

### LF path
- `global_lf_video_or_crop -> encoder/projection -> global_lf_tokens`
- LF는 weak guide이며 reconstruction target이 아니다.

## frozen / trainable matrix
### Frozen
- Wan Self-Attn
- Wan Text Cross-Attn
- Wan FFN
- Wan VAE
- text encoder
- timestep / AdaLN 계열

### Trainable
- Anchor-Attn Q/K/V/O
- Global-LF-Attn Q/K/V/O
- position bias
- anchor / LF token projection / resampler
- `gamma_anchor`, `gamma_lf`
- `ZeroProj`
- optional `Norm_CA`

## 기본 구조 설정
- default canvas layers:
  - 40-layer Wan: `10,15,20,25`
  - 30-layer Wan: `8,12,16,20`
- `gamma_anchor = 1.0`
- `gamma_lf = 0.2 ~ 0.5`
- `ZeroProj = zero-init`
- prompt dropout: `0.7 ~ 0.9` 권장

## loss contract
- 기본 loss = diffusion MSE on unknown region
- `loss_mask = unknown region`
- known region weight는 `0.0` 또는 매우 작게 둔다.
- LF reconstruction loss는 금지한다.

## ablation 우선순위
1. baseline Wan2.1 without CAA
2. + Anchor-Attn only
3. + Global-LF-Attn only
4. + Anchor-Attn + Global-LF-Attn parallel
5. LF mode ablation
6. gate init / layer index ablation

## `train.py` 필수 CLI
- `--train_csv`
- `--val_csv`
- `--dataset_base_path`
- `--pretrained_wan_path`
- `--output_dir`
- `--batch_size`
- `--num_workers`
- `--lr`
- `--max_steps`
- `--save_interval`
- `--resume_from_checkpoint`
- `--use_wandb`
- `--wandb_project`
- `--wandb_run_name`
- `--canvas_layers`
- `--lf_mode`
- `--prompt_dropout`
- `--num_frames`
- `--target_fps`

## checkpoint / debug artifact 요구사항
checkpoint에는 최소한 다음이 남아야 한다.
- model weights
- optimizer state
- scheduler/global step
- wandb resume에 필요한 run metadata
- train CLI/config snapshot

debug artifact 권장:
- sampled direction 통계
- anchor width / height 통계
- overlap 통계
- lf_mode 기록
- gate 값(`gamma_anchor`, `gamma_lf`)
- validation sample output

## 필수 검증 매트릭스
### Unit checks
- sampler / mask / position / LF builder 단위 테스트
- geometry와 mask semantics assertion

### Integration checks
- forward-pass shape test
- frozen parameter / trainable parameter scope assertion
- selected canvas layer에만 CAA가 삽입되는지 확인
- legacy `enable_layout_attn` path가 켜지지 않는지 확인

### Smoke checks
- 1-step train smoke
- resume smoke
- validation sample 1회 저장 확인

## 8-GPU train shell deliverable 요구사항
Ralph는 최종적으로 `HRVO/scripts/train_8gpu_hrvo.sh` 수준의 **재현 가능한 8-GPU train shell 하나**를 제공해야 한다.

필수 조건:
- 8개 GPU 병렬 실행
- resume 가능
- wandb 옵션 연결 가능
- HRVO 최종 `train.py` 엔트리를 직접 호출
- legacy `diffsynth/examples/wanvideo_outpaint/model_training/train.py`를 호출하지 않음
- launcher는 `torchrun` 또는 `accelerate` 중 하나를 선택하되, 문서와 shell에서 일관성 유지

## v1에서 미룰 것
- full finetuning 확대
- VACE training integration
- 복잡한 multi-stage schedule 확장
- complexity-aware inference와 결합된 training curriculum

## Ralph 구현 완료 판정
- `train.py`가 main stream / condition path / loss contract를 위반하지 않는다.
- adapter-only 학습 경계가 유지된다.
- unknown-region masked loss가 정확히 반영된다.
- validation / checkpoint / resume / wandb 경로가 명확하다.
- 최종 8-GPU shell이 새로운 `train.py`를 직접 호출한다.
