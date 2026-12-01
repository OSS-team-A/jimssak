# AI 1 → AI 2 연결 규칙 (2026-11-26 합의 반영)

코드: `src/jimssak_ai1/ai2_adapter.py` (변환), `src/jimssak_ai1/service_recognizer.py` (분석기용 `recognize`).
테스트: `tests/test_ai2_adapter.py` (팀 레포 `MeasurementJob` 규격 검증 포함).

| AI 2 요청 | 구현 |
|---|---|
| ① `pixel_rotation_ccw` = 0 | 항상 0. 좌표는 회전 적용 후 표시 방향 |
| ① `annotation_size_px` = 회전 후 [가로, 세로] | 언니방영상 → [1080, 1920] (확인) |
| ① 긴 변 1920 초과 시 축소 | 배율 = 1920 / 긴 변. 박스·마스크·크기를 같이 줄임(영상은 그대로). 4K → [1920, 1080] (테스트) |
| ② 측정 단위 = 재등장 그룹 ID | 자동 병합된 그룹만 하나의 `track_id`(예: `G00001`). 같은 프레임에 함께 보인 트랙은 병합 안 함 |
| ② '제안'은 따로 | 임계값 -0.10 ~ 임계값 미만 쌍은 묶지 않고 `ai2_recognition_extra.json`의 `link_suggestions` |
| ② confidences = 그룹 키, 구성 트랙 conf 평균 | 그대로 |
| ③ 조각 2개 이상 → 모두 합친 `mask_rle` | 행 우선, 배경부터, 합계 = 가로×세로. 1조각이면 `mask_polygon_px`, 둘 중 하나만 |
| ③ 잘림·가림 → `complete: false` | ⓐ 박스가 화면 가장자리 3px 안 ⓑ 마스크 2조각 이상 ⓒ 다른 물체 마스크가 박스 면적 15% 이상을 덮음. 이유는 `incomplete_reasons` |
| ④ 붙박이장 의심 → ~~확인 필요~~ **측정 입력에서 뺌 (2026-12-01 변경)** | 같은 종류 수납 가구(cabinet·drawer_chest·wardrobe·bookshelf) 3개 이상이 맞닿아 늘어선 장면이 3프레임 이상인 그룹은 보내지 않고 `ai2_recognition_extra.json`의 `excluded_builtin`에 남김. `exclude_builtin: false`면 예전처럼 `review_codes`에 `builtin_suspect`만 |

기본값: AI 1이 `needs_review`(짧거나 신뢰도 낮은 트랙)로 둔 것은 측정 입력에서 뺀다(`include_needs_review` 설정으로 변경 가능).

## AI 2 쪽에서 해 줘야 하는 것
- `ai/service/pipeline.py`의 `Recognition`에 `review_codes: dict[str, list[str]] = field(default_factory=dict)` 필드를 추가하고
  결과의 `review_codes`에 합쳐 주기. 필드가 생기기 전까지는 `recognition.ai1_extra["review_codes"]` 임시 속성으로 전달된다.

## 쓰는 법
- 서버 실행 결과에 바로 쓸 파일이 생긴다: `api/ai2_measurement_job.json`(→ `--prepared-job`으로 측정 시험), `api/ai2_recognition_extra.json`.
- 분석기에 연결:
  ```bash
  export PYTHONPATH=$PYTHONPATH:ai/training/ai1/src
  export JIMSSAK_AI1_SEG_WEIGHTS=<세그멘테이션 best.pt> JIMSSAK_AI1_REID_HEAD=<B2_reid_head_best.pt> JIMSSAK_AI1_RELINK_THRESHOLD=<값>
  python -m ai.service.worker --server http://localhost:8000 --recognizer jimssak_ai1.service_recognizer:recognize
  ```
- 확인한 것(개발 PC, CPU): 팀 레포 `load_recognizer`로 불러 언니방영상 앞 60프레임 → `Recognition` 생성, `VideoInput` 검증 통과.
  붙박이장 규칙은 합성 테스트로만 확인(실제 영상에서 맞게 잡히는지는 max 결과로 확인 필요).

## 추가 규칙 (2026-12-01)
- **표시 프레임 수 제한**: AI 2 측정 단계는 영상당 표시 프레임을 180장까지만 받는다(`moving_video.MAX_KEYFRAMES`, 넘으면 오류).
  예전 변환은 물건이 보이는 모든 프레임을 보내 실제 영상에서 넘쳤다(언니방 581장, 360도 영상 1008장).
  이제 팀 어댑터와 같이 물건마다 등장 구간을 최대 8구간으로 나눠 구간마다 1장(잘리지 않은 것 → 마스크 큰 것 순)을 고르고,
  전체 100프레임 이하로 줄인다(`ai2_adapter.select_views`, 설정 `views_per_item`·`max_annotated_frames`). 줄인 뒤 언니방 81장, 360도 88장.
  고르기 전·후 수는 `extra.stats`의 `views_before_selection`·`frames_sent` 등에 남는다.
- `service_recognizer`: 작업마다 새 임시 폴더를 만들고 끝나면 지운다(`JIMSSAK_AI1_KEEP_WORK=1`이면 남김). 결과 영상은 저장하지 않는다(`--no-video`).
  재식별 모델은 분석기 프로세스에서 한 번만 불러 재사용한다.

## 윈도우 GPU PC 배포 묶음
- 원본: `deploy/windows_worker/` (설치·점검·실행·자동 시작 스크립트, `README_KO.txt`), 만들기: `make_worker_package.py`
- 묶음 = 팀 레포 `ai/`(지정 커밋) + AI 1 코드 + max4 m·max4 재식별 헤드 + DINOv2 캐시 + AI 2 깊이 모델(팀 Release, SHA 대조) + 정확한 패키지 버전 목록
- 분석기 키는 `worker.env`에만 넣고 명령줄·묶음·Git에는 넣지 않는다

## 붙박이 묶음 제외로 변경 (2026-12-01, 사용자 결정)
- 이유: 팀 분석기(`ai/service/pipeline.py`)의 `Recognition`에 `review_codes` 칸이 없어 `builtin_suspect` 표시가 결과에 반영되지 않았다.
  그래서 시험 결과에 주방장 문짝이 '수납장' 7개로 이사 물품 목록에 나왔다.
- 실제 영상 확인(max4 m, 이 PC):
  - 언니방: 보내는 그룹 21 → 14 (주방장 7개 빠짐, 정답 물건은 빠진 것 없음). 가스레인지(oven) 1개는 남음 — 서비스 경로에는 YOLOE 주방 단서가 없어서
  - 360도 영상: 23 → 13 (붙박이 수납장 10개 빠짐, 흰 붙박이 옷장 1개는 남음)
- 한계: 같은 수납장 3개를 나란히 둔 이동식 가구도 빠질 수 있다. 되살릴 수 있게 `excluded_builtin`에 그룹·품목·묶음 번호를 남긴다.
- AI 2 담당자에게 알릴 것: 11-26 합의(표시만)에서 바뀜
