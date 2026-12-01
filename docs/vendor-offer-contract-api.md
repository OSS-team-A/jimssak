# 업체 제안·계약서 초안 백엔드 계약 제안

SC-11의 A/B/C 업체 카드와 계약서 금액은 현재 프런트엔드의 **시연용 목데이터**다. 현재 백엔드의 `estimate` 응답은 아정당·예스2404 참고 가격이며 업체 제안이 아니다. 이 값을 특정 업체의 견적으로 해석하거나 계약 금액으로 저장하면 안 된다.

## 필요한 데이터

- `vendor`: 업체 ID, 법인/상호명, 대표자, 사업자등록번호, 전화번호, 주소, 활성 상태. 이 값은 실제 등록 업체에서 검증 후 저장한다.
- `offer_request`: 요청 ID, 이사 ID, 확정 목록의 버전 또는 스냅샷 ID, 출발지·도착지·일정·층수·승강기·사다리차 조건 스냅샷, 요청 시각, 상태(`pending|partial|completed|failed|expired`). 같은 요청을 재시도할 때 중복 생성하지 않을 idempotency key가 필요하다.
- `vendor_offer`: 제안 ID, 요청 ID, 업체 ID, 통화(KRW), 제안 총액, 금액 유형(`estimate|fixed`), 유효 기한, 포함·제외 작업, 고객이 할 일, 사다리차·현장 추가비 적용 여부, 작업 인원·차량, 계약금·잔금, 업체 메모, 상태(`submitted|withdrawn|expired`), 생성·수정 시각. 원본 제안 버전을 보존한다.
- `contract_draft`: 초안 ID, 선택한 제안 ID와 버전, 이사·목록·조건 스냅샷, 고객과 업체 정보, 운임·포장료·정리비·보관료·기타 비용·합계, 계약금·잔금, 특약, 상태(`draft|reviewed|signed|cancelled`), 생성·수정 시각. 가격이나 목록 변경 시 기존 초안을 조용히 덮어쓰지 않고 새 버전을 만든다.

## 필요한 API

| 요청 | 용도 | 응답에 반드시 필요한 값 |
| --- | --- | --- |
| `POST /api/v1/moves/{move_id}/offer-requests` | 확정 목록과 이사 조건을 업체에 전달 | `request_id`, `status`, `inventory_version`, `created_at` |
| `GET /api/v1/moves/{move_id}/offer-requests/{request_id}` | 새로고침·재진입 후 요청 상태 복원 | `status`, `offers[]`, `error` |
| `GET /api/v1/moves/{move_id}/offers` | 실제 업체 제안 카드 표시 | `offer_id`, `vendor`, `amount`, `amount_type`, `valid_until`, `included_work`, `excluded_work`, `customer_work`, `extra_charges`, `conditions`, `status` |
| `POST /api/v1/moves/{move_id}/contract-drafts` | 선택 제안과 현재 목록으로 초안 생성 | `draft_id`, `offer_id`, `offer_version`, `status`, `missing_fields[]` |
| `GET /api/v1/moves/{move_id}/contract-drafts/{draft_id}` | 계약서 미리보기·재진입 | 전체 계약서 필드, 스냅샷 버전, 상태 |
| `GET /api/v1/moves/{move_id}/contract-drafts/{draft_id}/pdf` | 서버에서 검증된 PDF 다운로드 | PDF 바이너리, 파일명, Content-Type |

## 동작 규칙

- 인증된 사용자와 유효한 비회원 이사 토큰의 접근 범위를 기존 이사 API와 일치시킨다. 로그아웃·만료·권한 없음은 구별 가능한 401/403/404 응답으로 준다.
- 업체 제안이 0건이면 빈 목록과 요청 상태를 반환한다. 시연용 업체를 실제 API 응답에 섞지 않는다.
- 목록 수량·치수·무게 또는 이사 조건이 바뀌면 제안이 어떤 스냅샷을 기준으로 했는지 표시한다. 오래된 제안으로 계약서를 만들 때는 재확인을 요구한다.
- 계약서의 고객명·연락처, 업체 법정 정보, 운임 세부 항목을 백엔드가 제공해야 한다. 값이 없으면 `missing_fields`로 알려주고 추측해서 채우지 않는다.
- 현재 프런트엔드는 SC-11 카드와 계약서 PDF를 시연용으로 명시한다. API가 준비되면 목데이터 모듈을 제거하고 응답 변환 코드를 UI 밖에 둔다.
