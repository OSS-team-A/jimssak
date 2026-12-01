# 업체 제안·계약서 초안 API 연동 기록

2026-12-01 배포된 `/openapi.json`과 최신 `main`의 `backend/app/api/offers.py`, `backend/app/schemas/offers.py`를 대조했다.

## 확인된 흐름

1. `POST /api/v1/moves/{move_id}/offer-requests`: 확정 목록·이사 조건의 스냅샷을 고정한다. 재시도에는 같은 `Idempotency-Key`를 보낸다. 목록 미확정은 409.
2. `GET /api/v1/moves/{move_id}/offer-requests/{request_id}`: `pending`·`partial` 상태일 때 2.5초마다 조회한다. `completed`이면 도착한 제안을 표시한다. 새로고침 시 `GET /api/v1/moves/{move_id}/offers`로 최근 요청을 복원한다.
3. 제안 카드의 `amount`, `amount_type`, `move_type`, 작업 범위와 `demo`, `stale`, `status`는 서버 응답으로 표시한다. `demo: true`는 시연용 가상 업체이고, `estimate`의 아정당·예스2404 참고 가격과 다르다. 오래되거나 철회·만료된 제안은 선택할 수 없다.
4. `POST /api/v1/moves/{move_id}/contract-drafts`에 선택한 `offer_id`를 보낸다. 서버가 제안 당시 스냅샷과 업체 정보를 담은 초안을 반환한다. 프런트엔드는 해당 초안으로 A4 PDF를 만든다. 누락 항목은 추측하지 않고 확인 필요로 표시한다.

## Swagger와 이전 제안 문서의 차이

- 계약서 **PDF 다운로드 API는 없다**. 이전에 제안한 `GET .../contract-drafts/{draft_id}/pdf`는 현재 OpenAPI에 없다.
- 계약서 초안 조회·수정 API는 있다: `GET/PATCH /api/v1/moves/{move_id}/contract-drafts/{draft_id}`. 현재 UI에는 초안 수정 화면이 없어 PATCH는 호출하지 않는다.
- `OfferRequestOut.status`는 `pending|partial|completed|expired`이고, `failed`는 없다.
- 업체 제안은 백엔드의 `OFFERS_DEMO=true`일 때 서버가 시연용 A/B/C 업체 응답을 만든다. 프런트엔드의 하드코딩된 제안 데이터는 제거했다.
- 실서버에서 개인 이사로 직접 요청·응답 검증은 하지 못했다. 배포 OpenAPI의 경로·스키마와 저장소의 API 구현을 대조했다.

## 남은 계약

백엔드가 공식 PDF를 제공하려면 검증된 계약서 초안 버전에 대한 PDF 엔드포인트와 파일명·Content-Type을 정의해야 한다. 현재 PDF는 서버 초안 JSON을 프런트엔드에서 렌더링한다. 고객 성명·연락처나 업체 세부 운임이 없는 경우 `missing_fields`에 남는다.
