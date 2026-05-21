# 02 Dataset Sampler

## 목적
이 문서는 Ralph가 dataset loader, sampler, mask, position contract를 구현할 때 따라야 하는 **data + tensor contract**다. 과거 실패를 반복하지 않기 위해 sampler 설명뿐 아니라 shape/semantic까지 함께 고정한다.

## 입력 데이터 계약
- CSV 기본 컬럼은 현재 dataset 기준으로 `video_path, caption`을 사용한다.
- loader는 alias를 허용한다.
  - video key: `video_path | video`
  - text key: `caption | prompt`
- 모든 sample은 `video-caption pair`를 전제로 한다.

## clip / frame 기본 가정
- 기본 clip length: `81 frames`
- 기본 target fps: `16`
- frame tensor order: `B, C, T, H, W`
- loader 단계에서는 raw clip을 최대한 그대로 읽고, geometry 의미는 sample builder가 책임진다.

## canonical canvas contract
- 최종 internal canvas: `1920×1088 (W×H)`
- 코드 tuple에서는 `canvas_hw=(1088, 1920)`로 명시한다.
- 원본이 `1920×1080`이면 내부 contract를 위해 `1088`로 padding 또는 정렬한다.

## alignment authority 확정
v1 window alignment는 **16 px**로 고정한다.

이유:
- 현재 repo의 geometry authority가 16-aligned contract를 사용한다.
- `512 -> 32` latent grid를 쓰는 Wan spatial stride와도 맞다.
- 기존 legacy path와 다르게 architecture는 바꾸더라도 geometry alignment 자체는 불필요하게 바꾸지 않는 편이 안전하다.

따라서 다음은 모두 16-aligned를 유지한다.
- target origin
- anchor origin / size endpoint
- minimum overlap
- LF crop origin
- tile planning grid

## sampler 역할 분리
### `data/sample_builder.py`
- 한 training sample 전체 orchestration 담당
- loader output을 받아 anchor / target / LF / mask / position / meta를 조합
- geometry consistency authority

### `data/anchor_sampler.py`
- anchor crop size/position 결정
- final canvas absolute coordinate 저장
- anchor의 role은 source/known structural reference

### `data/target_sampler.py`
- target 512×512 위치 결정
- direction balancing 수행
- anchor와의 최소 overlap 보장

### `data/mask_builder.py`
- known/unknown binary mask 생성
- latent mask / loss mask 생성

### `data/position_builder.py`
- target / anchor / LF absolute position 생성
- relative position field 생성
- direction / overlap metadata 생성

## anchor sampling contract
- anchor width: `512 ~ 1080`
- anchor height: `512 ~ 1080`
- 동일 temporal clip 내부에서 crop
- full canvas 기준 absolute coordinate를 저장한다.
- anchor는 training/inference 모두에서 구조적 reference이므로 좌표 정보가 반드시 남아야 한다.

## target sampling contract
- target size: `512×512`
- direction: `{left, right, top, bottom}`
- minimum target-anchor overlap: `128 px`
- dataset 전체 기준으로 direction bucket balancing을 둔다.
- v1에서는 geometry를 명확하게 유지하는 것이 우선이며, 지나치게 복잡한 heuristic sampling은 미룬다.

## mask semantics 고정
- `known = target ∩ anchor`
- `unknown = target - known`
- binary mask semantics:
  - known pixel = `1`
  - unknown pixel = `0`
- loss는 unknown 중심으로 계산한다.
- known 영역은 `0.0` 또는 매우 작은 가중치만 허용한다.

## latent / token contract
- target main latent path:
  1. `target_gt_video -> Wan VAE encode -> target_gt_latent`
  2. `noise, timestep sampling -> noisy_target_latent`
  3. `masked_target_latent = target_gt_latent * known_mask_latent`
  4. `binary_mask_latent = downsample(mask)`
- DiT main stream input은 `noisy_target_latent + masked_target_latent + binary_mask_latent` contract를 유지한다.
- attention query는 raw input이 아니라 **DiT hidden token**이다.

## tensor semantics에서 고정할 것
- canonical order: `B, C, T, H, W`
- latent / mask spatial alignment는 Wan latent grid와 일치해야 한다.
- relative position field order는 한 번 정하면 코드 전체에서 동일해야 한다.
- 권장 relative field:
  - `dy, dx, anchor_h, anchor_w, target_h, target_w`
- token flatten order는 한 번 정한 뒤 train/infer 동일하게 유지한다.

## sample dict 권장 스키마

```python
{
    'noisy_target_latent': ...,
    'masked_target_latent': ...,
    'binary_mask_latent': ...,
    'loss_mask_latent': ...,
    'anchor_tokens': ...,
    'global_lf_tokens': ...,
    'target_pos': ...,
    'anchor_pos': ...,
    'global_lf_pos': ...,
    'relative_position': ...,
    'caption': ...,
    'meta': {
        'video_path': ...,
        'direction': ...,
        'overlap_w': ...,
        'overlap_h': ...,
        'window_alignment': 16,
        'canvas_hw': (1088, 1920),
    },
}
```

## 필수 검증 항목
### Unit-level
- target shape가 항상 512×512인지
- anchor-target overlap이 항상 128px 이상인지
- direction bucket이 심하게 쏠리지 않는지
- abs/rel coordinate가 self-consistent한지
- mask semantics가 `known=1, unknown=0`으로 유지되는지
- 모든 geometry field가 16-aligned인지

### Integration-level
- train/infer가 같은 tensor order를 쓰는지
- sample dict key가 downstream model/infer 경로와 충돌하지 않는지

## Ralph 구현 완료 판정
- sampler 관련 파일이 책임 분리대로 나뉜다.
- CSV alias, clip length, canvas contract, alignment authority, mask semantics가 코드/주석/CLI에서 일관된다.
- sample dict에 geometry와 meta가 빠지지 않는다.
- token/tensor contract가 추론 경로와 충돌하지 않는다.
