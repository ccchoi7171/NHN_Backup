# HRVO Inference Flow (As-Built)

> 이 문서는 **현재 구현된 inference flow**를 코드 기준으로 정리한 as-built 문서다.
> 계획서가 아니라, **지금 `HRVO/infer.py`와 `HRVO/inference/*`가 실제로 수행하는 순서와 제약**을 적는다.
> 이후 수정 시 어떤 파일/함수를 건드려야 하는지 바로 잡을 수 있도록 작성한다.

---

## 0. 기준 파일

- Entry point: `HRVO/infer.py`
- Launch script: `HRVO/scripts/infer_hrvo.sh`
- Stage1 global prior: `HRVO/inference/vace_global_prior.py`
- LF projection: `HRVO/inference/lf_projection.py`
- Tile planner: `HRVO/inference/tile_planner.py`
- Round state: `HRVO/inference/round_manager.py`
- Tile generation: `HRVO/inference/tiled_infer.py`
- Merge: `HRVO/inference/merge.py`
- Model wrapper: `HRVO/models/wan_outpaint_model.py`
- Shared constants/export: `HRVO/common.py`

---

## 1. 현재 inference의 최상위 구조

현재 inference는 **2-stage** 구조다.

1. input video 로드 및 `512x512` source 준비
2. stage1: VACE global prior 생성
3. stage1 결과를 LF canvas로 projection
4. stage2: tiled Wan + CAA generation
5. `1920x1088` 내부 canvas 저장
6. center crop으로 `1920x1080` export 저장
7. manifest / tile meta 저장

즉 현재 구조는:

- **stage1 = coarse global prior**
- **stage2 = tile-by-tile outpaint refinement**

---

## 2. launcher 기준 실행 구조

실행 스크립트:

- `HRVO/scripts/infer_hrvo.sh`

기본 환경 변수:

- `INPUT_VIDEO=$ROOT/dataset/test/WRltPkM5tic_216_0to109.mp4`
- `PROMPT=`
- `VACE_MODEL_PATH=$ROOT/HRVO/checkpoints/Wan-AI/Wan2.1-VACE-1.3B`
- `WAN_MODEL_PATH=$ROOT/HRVO/checkpoints/Wan-AI/Wan2.1-T2V-1.3B`
- `CAA_CHECKPOINT=`
- `OUTPUT_DIR=$ROOT/output/hrvo_final_infer`
- `FINAL_WIDTH=1920`
- `FINAL_HEIGHT=1080`
- `TILE_SIZE=512`
- `TILE_OVERLAP=128`
- `NUM_ROUNDS=1`
- `LF_MODE=gaussian_sigma40`
- `STEPS=30`
- `GUIDANCE_SCALE=5.0`
- `TEXT_STRENGTH=0.2`
- `TEMPORAL_CHUNK_SIZE=17`
- `SEED=1`

실행 형태:

```bash
python -m HRVO.infer ...
```

---

## 3. CLI argument 실제 사용 현황

### 실제 동작에 직접 연결되는 것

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
- `--temporal_chunk_size`
- `--lf_mode`
- `--num_rounds`
- `--seed`
- `--guidance_scale`
- `--text_strength`
- `--num_frames`
- `--num_inference_steps`
- `--torch_dtype`

### 현재 해석 시 중요한 점

1. `--guidance_scale`는 stage1 VACE cfg에도 들어간다.
2. stage2 tile generation에서는 그대로 쓰지 않고:

```text
tile_guidance_scale = guidance_scale * text_strength
```

으로 축소된 값이 실제 stage2 CFG scale로 들어간다.

즉 현재 구현에서 `text_strength`는 단순 메타값이 아니라 **stage2 guidance 감쇠 계수**다.

---

## 4. 입력 전처리 실제 흐름

`HRVO/infer.py` 초반부 순서:

1. `read_video_tensor(args.input_video, num_frames=args.num_frames)`
2. `center_crop_square_video(..., size=512)`
3. prompt 결정
   - `args.prompt.strip()` 우선
   - 비어 있으면 input video 옆 `.txt` caption 사용
   - `.txt`가 없거나 비어 있으면 최종적으로 기본 fallback prompt
     - `"A coherent natural video continuation around the visible center patch."`
     를 사용
4. `input_source_512.mp4` 저장

즉 현재 inference source는 항상 **중앙 crop 기반 512x512 정사각형 video**다.

---

## 5. stage1: VACE global prior 실제 동작

관련 파일:

- `HRVO/inference/vace_global_prior.py`

### 5.1 control canvas 구성

현재 VACE control canvas 해상도:

- `VACE_HW = (480, 832)`

source 512 clip은 다음 구조로 VACE control에 들어간다.

- `227x227` 크기로 resize
- `832x480` 검은 canvas 중앙에 paste
- 같은 위치에 흰색 box mask 생성

즉 현재 stage1은 **작은 중심 source를 가진 wide control canvas**를 만든다.

### 5.2 VACE 호출 파라미터

- `prompt`
- `negative_prompt=NEGATIVE_PROMPT` 고정 문자열
- `vace_video=controls`
- `vace_video_mask=masks`
- `vace_reference_image=reference_image`
- `vace_scale=1.0`
- `seed`
- `cfg_scale=args.guidance_scale`
- `num_inference_steps=args.num_inference_steps`
- `num_frames=source_video.shape[1]`
- `height=480`
- `width=832`
- `tiled=True`

중요 caveat:

- stage1 VACE에 넘기는 `tokenizer_root`는 `vace_model_path` 기준이 아니라, `HRVO/infer.py`에서 **`wan_model_path` 기준으로 resolve**한 값을 전달한다.

### 5.3 stage1 산출물

`output_dir/stage1_vace/` 아래:

- `vace_output_raw.mp4`
- `vace_meta.json`

그리고 `run_vace_global_prior(...)` 반환값:

- `video_tensor`
- `{ box, output_dir }`

### 5.4 메모리 정리

stage1 종료 시 현재 구현은 명시적으로:

- `del pipe`
- `del video`
- `del controls`
- `del masks`
- `del reference_image`
- `gc.collect()`
- `torch.cuda.empty_cache()`

를 수행한다.

즉 VACE 이후 stage2 메모리 여유 확보를 위한 정리가 들어가 있다.

---

## 6. stage1 -> LF canvas projection

관련 파일:

- `HRVO/inference/lf_projection.py`
- 호출부: `InferenceLFProjector().project(vace_video, lf_mode=args.lf_mode)`

현재 결과:

- `lf_canvas` 생성
- `stage1_lf_canvas_1920x1088.mp4` 저장

즉 stage2는 VACE raw video를 직접 쓰는 것이 아니라, **projection된 LF canvas**를 쓴다.

---

## 7. stage2 모델 로드 방식

관련 함수:

- `load_wan_pipe()`
- `load_model_config_from_checkpoint()`

### 7.1 Wan pipe 로드

현재 로드 파일:

- `diffusion_pytorch_model.safetensors`
- `models_t5_umt5-xxl-enc-bf16.pth`
- `Wan2.1_VAE.pth`
- tokenizer root: `google/umt5-xxl`

tokenizer root 우선순위:

1. `<wan_model_path>/google/umt5-xxl`
2. `repo_root/models/Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl`

### 7.2 CAA config 로드

- `--caa_checkpoint`가 있으면 checkpoint의 `model_config` 사용
- 없으면 `HRVOCAAConfig()` default 사용

### 7.3 CAA weight 로드

`--caa_checkpoint`가 있으면:

- `model.load_trainable_state_dict(payload["model_state"])`
- 결과를 `checkpoint_load_report.json`으로 저장

즉 현재 inference checkpoint는 **adapter trainable state only**를 주입한다.

---

## 8. stage2 tiled generation 실제 구조

관련 파일:

- `HRVO/inference/tiled_infer.py`

최상위 호출:

```python
run_tiled_generation(...)
```

입력 핵심:

- `model`
- `pipe`
- `source_video`
- `lf_canvas`
- `prompt`
- `tile_size`
- `tile_overlap`
- `temporal_chunk_size`
- `num_rounds`
- `final_width`
- `final_height`
- `seed`

현재 실제 stage2 CFG scale:

```text
tile_guidance_scale = guidance_scale * text_strength
```

---

## 9. prompt embedding 처리

`encode_prompt(...)`에서:

- tokenizer 수행
- text encoder 수행
- padding 이후 부분 zero-out

또한 CFG를 위해:

- positive prompt embedding
- empty string negative embedding

을 둘 다 만든다.

즉 stage2 CFG는 **빈 문자열 unconditional branch** 기반이다.

추가 caveat:

- 실제 CFG 분기는 `guidance_scale != 1.0`일 때만 탄다.
- `guidance_scale == 1.0`이면 unconditional/conditional 2-branch CFG를 만들지 않고 단일 conditional forward만 수행한다.

---

## 10. temporal chunking 실제 동작

현재 전체 video는 `temporal_chunk_size` 단위로 쪼갠다.

예: 81 frame, `temporal_chunk_size=17`이면 chunk는 대략

- [0:17]
- [17:34]
- [34:51]
- [51:68]
- [68:81]

각 chunk마다:

1. `chunk_source`
2. `chunk_lf`
3. `RoundManager(source_video=chunk_source, source_rect=centered_source_rect())`
4. `generator.manual_seed(seed + chunk_start)`

를 새로 만든다.

즉 현재는 **시간축 chunk별로 독립적인 round canvas state**를 운용한다.

---

## 11. tile planning 실제 동작

관련 파일:

- `HRVO/inference/tile_planner.py`

현재 planner:

- `GridTilePlanner(tile_hw=(tile_size, tile_size), overlap=tile_overlap)`

현재 규칙:

1. canvas는 `1088x1920`
2. tile 기본은 `512x512`
3. stride는 `tile_size - tile_overlap`
4. 중앙 source rect는 제외
5. 나머지 tile을 source 중심과의 Manhattan distance 기준 정렬
6. 동률이면 `top`, `left` 정렬
7. 정렬 후 `order` 부여

즉 현재 tile order는 **중앙 source에서 가까운 순서**다.

---

## 12. round scheduling 실제 동작

`num_rounds`는 실제로 동작한다.

현재 구현은 planned tile list를 contiguous band로 나눈다.

절차:

1. `effective_rounds = max(num_rounds, 1)`
2. `divmod(len(planned_tiles), effective_rounds)`
3. 앞쪽 round가 1개씩 더 먹는 방식으로 분배
4. round별 tile list 순회

즉 현재 `num_rounds=2`면 **tile 순서를 앞/뒤 두 band로 나눠 한 번 더 나누어 진행**한다.

---

## 13. 각 tile의 실제 generation flow

핵심 함수:

- `infer_single_tile(...)`

현재 한 tile의 실제 순서는 아래와 같다.

### 13.1 현재 canvas에서 crop

- `known_tile = crop_video(current_canvas, target_rect)`
- `known_mask_tile = crop_video(current_known_mask, target_rect)`
- `lf_crop = crop_video(lf_canvas, target_rect)`

### 13.2 anchor 구성

현재 구현은:

```python
anchor_rect = target_rect
anchor_video = known_tile * known_mask_tile
```

즉 inference에서는 별도 sampled anchor rect를 쓰지 않고, **현재 target tile 자기 자신을 anchor rect로 둔다.**

이 부분은 향후 수정 요구가 매우 많이 걸릴 수 있는 핵심 포인트다.

### 13.3 VAE encode

- `known_tile -> known_latent`
- `anchor_video -> anchor_latent`
- `lf_crop -> lf_latent`

### 13.4 latent init

- `binary_mask_latent = downsample_mask_video(known_mask_tile, known_latent.shape[2:])`
- `latent_noise = torch.randn(...)`
- `latents = binary_mask_latent * known_latent + (1 - binary_mask_latent) * latent_noise`

즉 known 영역은 고정하고 unknown 영역만 noise로 시작한다.

### 13.5 위치/상대위치 텐서

현재 구현은 다음 tensor를 만든다.

- `target_pos`
- `anchor_pos`
- `lf_pos`
- `anchor_rel`
- `lf_rel`

중요:

- 여기서는 `1088.0`, `1920.0`이 코드에 직접 들어가 있다.
- 즉 현재는 common constant helper를 재사용하지 않고 **하드코딩된 canvas normalization**을 사용한다.

### 13.6 denoising loop

각 timestep마다:

- CFG면 batch 2배로 복제
- unconditional / conditional noise pred 계산
- `noise_uncond + guidance_scale * (noise_cond - noise_uncond)`
- scheduler step
- known region latent 재주입

즉 현재 tile diffusion은 **매 step마다 known latent를 다시 덮어써서 보존**한다.

### 13.7 decode 및 merge 준비

- 최종 latent decode
- `unknown_mask_tile = 1 - known_mask_tile`
- meta 구성

meta에는 현재:

- `target_rect`
- `anchor_rect`
- `known_fraction`

이 들어간다.

---

## 14. RoundManager / merge 실제 역할

관련 파일:

- `HRVO/inference/round_manager.py`
- `HRVO/inference/merge.py`

현재 `RoundManager`는 chunk마다:

1. 빈 `1088x1920` canvas 생성
2. 중앙 source rect에 source clip paste
3. hard known mask를 source 영역에 1로 설정
4. `CanvasAccumulator`를 통해 tile 결과 누적

`CanvasAccumulator`의 실제 merge 규칙은 단순 overwrite가 아니다.

- tile은 `gaussian_weight_map(...)` 기반 weight를 사용해 누적된다.
- 내부적으로는 `value_sum / weight_sum` 형태의 **가중 평균 canvas**를 만든다.
- 단, 중앙 source 등 `hard_known_mask == 1`인 영역은 항상 원본 source canvas를 유지한다.
- generated tile은 tile 전체를 덮는 것이 아니라, **`tile_unknown_mask`이면서 hard-known이 아닌 영역만** 누적 반영된다.

즉 round manager는 “현재까지 채워진 canvas 상태”와 “known mask 상태”를 관리하고, merge는 **gaussian weighted accumulation + hard-known 보존** 정책을 따른다.

---

## 15. output 및 export 실제 동작

관련 파일:

- `HRVO/common.py`

현재 상수:

- internal canvas: `CANVAS_HW = (1088, 1920)`
- export canvas: `CANVAS_EXPORT_HW = (1080, 1920)`

현재 export 규칙:

- `final_canvas_1920x1088.mp4`는 raw internal canvas 저장
- `final_export_1920x1080.mp4`는 1088에서 중앙 1080으로 crop

중요:

- `export_canvas(...)`는 사실상 현재
  - `(1088, 1920)` raw
  - `(1080, 1920)` export
  두 경우만 지원한다.
- 다른 `final_width/final_height` 조합은 현재 일반화되어 있지 않다.

즉 CLI에 `final_width`, `final_height`가 있지만, 실제 안정 지원 타겟은 **1920x1080 export**다.

---

## 16. inference 산출물 구조

최상위 `output_dir` 아래 주요 산출물:

- `input_source_512.mp4`
- `stage1_lf_canvas_1920x1088.mp4`
- `infer_manifest.json`
- `checkpoint_load_report.json` (checkpoint 사용 시)
- `stage1_vace/`
  - `vace_output_raw.mp4`
  - `vace_meta.json`
- `stage2_tiled/`
  - `final_canvas_1920x1088.mp4`
  - `final_export_1920x1080.mp4`
  - `tile_meta.json`

`tile_meta.json`에는 현재:

- 각 tile meta list
- `num_tiles`
- `steps`
- `temporal_chunk_size`
- `num_chunks`
- `num_rounds`
- `final_export_hw`

가 기록된다.

또 각 tile meta에는 추가로:

- `order`
- `round_index`
- `temporal_range`

가 들어간다.

즉 round/temporal chunk가 실제 기록으로 남는다.

---

## 17. 현재 구현에서 중요한 고정/하드코딩 포인트

1. input은 항상 `512x512` center crop source로 시작한다.
2. stage1 VACE는 `832x480` control canvas + 중앙 `227x227` source box 구조다.
3. stage2 guidance는 `guidance_scale * text_strength`다.
4. inference anchor는 현재 `anchor_rect = target_rect`다.
5. position normalization은 `1088/1920` 하드코딩이다.
6. internal canvas는 `1920x1088`, 최종 export는 `1920x1080` center crop이다.
7. `num_rounds`는 실제 round band scheduling에 연결되어 있다.
8. `temporal_chunk_size`는 실제 시간축 chunk 분할에 연결되어 있다.

이 부분들이 수정 요청이 가장 많이 들어올 likely hot spot이다.

---

## 18. 수정 포인트 빠른 맵

### A. input crop / source 배치 방식을 바꾸고 싶을 때

- `HRVO/infer.py`
- `HRVO/common.py`
- `HRVO/inference/vace_global_prior.py`

### B. VACE control box 크기/위치를 바꾸고 싶을 때

- `HRVO/inference/vace_global_prior.py`
- 특히:
  - `paste_box_coords()`
  - `build_vace_control_frames()`

### C. LF canvas 생성 정책을 바꾸고 싶을 때

- `HRVO/inference/lf_projection.py`
- `HRVO/infer.py`

### D. tile ordering / overlap / round scheduling을 바꾸고 싶을 때

- `HRVO/inference/tile_planner.py`
- `HRVO/inference/tiled_infer.py`

### E. inference anchor 정책을 바꾸고 싶을 때

- `HRVO/inference/tiled_infer.py`
- 현재 핵심 줄:
  - `anchor_rect = target_rect`
  - `anchor_video = known_tile * known_mask_tile`

### F. merge 정책을 바꾸고 싶을 때

- `HRVO/inference/merge.py`
- `HRVO/inference/round_manager.py`

### G. export 규칙을 바꾸고 싶을 때

- `HRVO/common.py`
- 특히:
  - `export_canvas_to_1080p()`
  - `export_canvas()`
  - `write_video_tensor()`

### H. stage2 conditioning / CFG를 바꾸고 싶을 때

- `HRVO/inference/tiled_infer.py`
- `HRVO/models/wan_outpaint_model.py`

---

## 19. 현재 구현 기준 known gap / 제한

현재 as-built 기준으로 남아 있는 제한:

- arbitrary final resolution 일반화 없음
- anchor policy가 매우 단순함 (`target_rect` self-anchor)
- position normalization helper 공통화 미완료
- stage1과 stage2 간 더 정교한 bridge logic 없음
- tile guidance가 `guidance_scale * text_strength`라는 단순 policy

이것들은 현재 코드가 “틀렸다”기보다, **지금 구현 범위가 여기까지라는 뜻**에 가깝다.

---

## 20. 현재 구현과 맞는 검증 흔적

이미 확인된 inference 관련 검증:

- launcher syntax: `bash -n HRVO/scripts/infer_hrvo.sh`
- import/help check: `python -m HRVO.infer --help`
- smoke infer output:
  - `output/hrvo_infer_smoke_v9_round2_1080/stage2_tiled/final_export_1920x1080.mp4`
- final infer output:
  - `output/hrvo_final_infer/stage2_tiled/final_export_1920x1080.mp4`
- `ffprobe` 확인:
  - `1920x1080`
  - `81 frames`
  - `16 fps`

---

## 21. 한 줄 요약

현재 HRVO inference flow는 **512 source 입력 -> VACE 기반 global prior -> LF canvas projection -> chunked / rounded tile diffusion -> 1920x1088 internal canvas -> 1920x1080 export** 구조다.
