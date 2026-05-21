# 06 Code Structure

## 목적
이 문서는 Ralph가 구현 파일을 어디에 둘지 흔들리지 않도록 하는 **final repo ownership map**이다. 이번 v1의 핵심은 기능 구현보다도 **올바른 위치와 경계**를 지키는 것이다.

## 최종 core layout

```text
HRVO/
  data/
    sample_builder.py
    anchor_sampler.py
    target_sampler.py
    global_lf_builder.py
    mask_builder.py
    position_builder.py

  models/
    wan_outpaint_model.py
    visual_condition_attention.py
    anchor_attention.py
    global_lf_attention.py
    position_bias.py
    condition_encoders.py
    adapter_gates.py
    zero_init.py

  inference/
    vace_global_prior.py
    lf_projection.py
    tile_planner.py
    tiled_infer.py
    merge.py
    round_manager.py

  train.py
  infer.py
```

## shell deliverable 위치
core code는 위 구조를 따른다. 최종 launcher shell은 core layout을 어지럽히지 않기 위해 다음처럼 둔다.

```text
HRVO/scripts/
  train_8gpu_hrvo.sh
  infer_hrvo.sh
```

최종 shell deliverable 이름은 `train_8gpu_hrvo.sh`와 `infer_hrvo.sh`로 고정한다. **8-GPU train shell 1개 + inference shell 1개** deliverable 자체도 고정이다.

## 구현 경계 (Boundary) 명시
v1의 실제 구현 책임은 **HRVO 로컬 구조 안**에 둔다. Ralph는 다음 경로를 core implementation home으로 삼지 않는다.
- `diffsynth/diffsynth/models/wan_video_outpaint_*`
- `diffsynth/diffsynth/pipelines/wan_video_outpaint*`
- `diffsynth/examples/wanvideo_outpaint/*`
- `hrvo_first_train.sh`

허용되는 것은 다음뿐이다.
- stock Wan contract를 읽기 위한 reference
- launcher / checkpoint 관례 참고
- 아주 얇은 compatibility shim

즉, **구현은 HRVO에 새로 세우고 legacy repo는 참조만 한다.**

## 파일별 책임
### `data/sample_builder.py`
- training sample orchestration의 최종 entry
- anchor/target/LF/mask/position 조합
- geometry consistency authority

### `data/anchor_sampler.py`
- anchor crop size/position sampling
- anchor absolute coordinate 저장

### `data/target_sampler.py`
- target 512×512 sampling
- direction balancing
- overlap constraint enforcement

### `data/global_lf_builder.py`
- training LF 생성
- infer LF projection contract와 같은 `lf_mode` vocabulary 유지

### `data/mask_builder.py`
- known/unknown mask
- latent mask
- loss mask

### `data/position_builder.py`
- absolute/relative position generation
- direction / overlap metadata

### `models/wan_outpaint_model.py`
- stock WanModel wrapping/subclassing
- selected layers에만 local CAA stage 삽입
- stock self-attn / text cross-attn / FFN freeze 관리
- legacy `enable_layout_attn` path 비사용 보장

### `models/visual_condition_attention.py`
- `Norm_CA -> Anchor-Attn / Global-LF-Attn parallel -> gated fusion` stage
- visual condition stage orchestration

### `models/anchor_attention.py`
- target hidden query + anchor token KV
- target-anchor bias 처리

### `models/global_lf_attention.py`
- target hidden query + LF token KV
- target-global abs/rel bias 처리
- low-confidence LF branch 의미 유지

### `models/position_bias.py`
- relative/absolute bias utilities
- bucketed bias 또는 MLP bias의 구현 중심점

### `models/condition_encoders.py`
- anchor latent → anchor token projection
- LF video/crop → LF token projection
- resampler / pooling / patch projection

### `models/adapter_gates.py`
- `gamma_anchor`, `gamma_lf` 정의
- optional confidence scheduling helper

### `models/zero_init.py`
- zero-init projection 및 helper
- safe residual start 보장

### `inference/vace_global_prior.py`
- source를 VACE canvas에 배치
- VACE 실행
- stage-1 output 관리

### `inference/lf_projection.py`
- VACE output → final LF canvas projection
- LF mode 적용

### `inference/tile_planner.py`
- regular grid planning
- overlap 보장
- optional complexity-aware placement 확장 포인트

### `inference/tiled_infer.py`
- 각 tile별 denoising main runtime
- CAA condition 주입 entry

### `inference/merge.py`
- Gaussian weighted merge
- overlap fusion helper
- known-region reclamp helper

### `inference/round_manager.py`
- round 1 / round 2+ anchor lifecycle 관리
- previous round output 연결

### `train.py`
- 공식 training entrypoint
- CLI / distributed launch target
- validation / checkpoint / wandb orchestration

### `infer.py`
- 공식 inference entrypoint
- stage1 + stage2 orchestration
- shell이 직접 호출할 대상

## reference repo 사용 가이드
### `diffsynth/`에서 참고 가능
- stock Wan runtime과 launcher 관례
- general tiled generation runtime 감각
- checkpoint 저장/재개 패턴

### `diffsynth/`에서 참고 금지
- `SAM` 필수 인자 구조
- `layout_attn` checkpoint contract
- old `examples/wanvideo_outpaint`를 최종 main home으로 삼는 것

### `FYC/`에서 참고 가능
- 아이디어 출발점
- outpainting task intuition
- round/merge 감각

### `FYC/`에서 참고 금지
- SAM anchor path
- old outpainting YAML/CLI contract를 그대로 이식
- 제한적인 old round helper를 재사용

## 명시적 구조 금지 사항
- `examples/wanvideo_outpaint_caa/`를 최종 메인 코드 위치로 삼지 않는다.
- data/model/inference 책임을 다시 한 파일에 뭉치지 않는다.
- shell script 안에 핵심 로직을 묻어버리지 않는다.
- legacy compatibility shim을 v1의 core 구조보다 우선하지 않는다.

## 최종 검증 체크
- 구현 파일이 이 ownership map을 따른다.
- shell 두 개가 각각 새 `train.py`, 새 `infer.py`를 직접 호출한다.
- legacy path는 reference로만 남고 핵심 구현에서 분리된다.

## Ralph 구현 완료 판정
- 실제 구현 파일이 이 ownership map을 따른다.
- core code는 사용자가 요구한 compact layout에 놓인다.
- shell deliverable은 별도 launcher로 정리되되 core 구조를 오염시키지 않는다.
- legacy reference와 final implementation 경계가 분명하다.
