# 짐싹 최종 UI 프론트 흐름

디자인 기준: Figma `[최종] 짐싹 ui - 11/24수정` 섹션 (`531:8299`). 다른 섹션의 예시는 구현 기준으로 쓰지 않는다. 글꼴은 Figma 표기와 관계없이 Pretendard를 쓴다.

API는 모두 `/api/v1` 아래에 있다. 회원은 `Authorization: Bearer`로, 비회원은 `X-Guest-Token`으로 인증한다. 응답 형식은 Swagger(https://api.kyooo.shop/docs)를 기준으로 한다. 이 문서는 2026-12-03 `main` 기준이다.

## 화면과 API

| 흐름 | 경로 | 화면 | 쓰는 API |
| --- | --- | --- | --- |
| 시작·계정 | `/`, `/guide`, `/login`, `/signup` | 홈, 가이드·FAQ, 이메일 로그인·가입 | `POST /auth/signup`, `/auth/login`, `/auth/refresh`, `/auth/logout`, `GET /auth/me`, 로그인 시 비회원 이사 이전 `POST /moves/{id}/claim` |
| 촬영 | `/capture` | 준비·권한, 촬영, 촬영 검토(영상 미리보기) | `POST /moves`, `POST /moves/{id}/media` |
| 이사 정보 | `/move-info` | 출발지·도착지·일정 입력, 주소 검색 | `GET /addresses`, `PATCH /moves/{id}`, `GET /moves/{id}` |
| 분석 | `/analysis` | 분석 대기·완료·실패. 실패하면 "영상 다시 촬영하기" | `GET /moves/{id}/analysis` |
| 이사 전 채팅 | `/chat` | 목록 안내 → 질문 3개 → 이사 조건 → 이사 유형별 예상 비용 → 명세서 → 업체 제안·계약서 초안 | `POST /moves/{id}/chat`, `/chat/apply`, `POST /moves/{id}/estimate`, `GET /moves/{id}/offers`, `POST /moves/{id}/offer-requests`, `GET /offer-requests/{rid}`, `GET·POST /moves/{id}/contract-drafts`, `GET /contract-drafts/{did}`, `POST /contract-drafts/{did}/finalize` |
| 이삿짐 목록 | `/inventory` | 목록·수량 수정·상세 사진. 이사 후 화면에서 열면 읽기 전용("확정") | `GET /moves/{id}/inventory`, `POST·PATCH·DELETE /inventory/items`, `POST·DELETE /inventory/confirm`, 사진 `GET /moves/{id}/analysis/photos/...` |
| 결과 | `/result` | 명세서·계약서 받기 | 위 PDF·계약서 API |
| 이사 기록 | `/history`, `/history/detail?moveId=` | 기록 목록(상태별 카드 1장), 상세(상태별 안내·최종 업체·하단 버튼) | `GET /moves?limit&offset`, `GET /moves/{id}`, `GET /moves/{id}/contract-drafts` |
| 이사 후 촬영·비교 | `/capture?mode=after`, `/analysis?mode=after` | 촬영 검토(SC-15C), 비교 대기·완료·실패(SC-15D·E·F) | `POST /moves/{id}/after-media`, `GET /moves/{id}/comparison` |
| 이사 후 검토 | `/after-chat`, `/after-review` | SC-16 채팅, SC-16A·B 이사 전후 목록(이상 없음/확인 필요, 직접 확인했어요·아직 못 찾았어요) | `GET /moves/{id}/comparison`, `PATCH /comparison/items/{item}`, `POST /comparison/chat`, `POST /comparison/complete` |

## 흐름과 데이터 규칙

- **시작:** 홈의 촬영 버튼은 로그인 없이 촬영으로 간다. 순서는 업로드 → 이사 정보 입력 → 분석 → 이사 전 채팅이다. SC 번호 순서로 이동을 추측하지 않는다.
- **기록 단계:** 기록 카드와 상세의 상태는 `GET /moves` 응답의 `stage` 하나로 정한다.
  - `preparing`: 목록 확정 전
  - `after_move`: 목록은 확정했고 이사 후 영상은 아직
  - `comparing`: 이사 후 영상을 올렸고 검토를 마치기 전
  - `done`: 이사 후 검토 완료
- **기록 상세 버튼:** 단계별로 이동이 다르다.
  - `preparing`: 이사 전 채팅으로 간다.
  - `after_move`: 이사 후 촬영으로 간다.
  - `comparing`: SC-16 채팅으로 간다.
  - `done`: 이사 후 목록을 연다. 닫으면 상세로 돌아온다.
- **비회원 이사:** `move_id`와 `X-Guest-Token`으로 접근한다. 비회원으로 만든 이사가 있는 탭에서 로그인하면 `POST /moves/{id}/claim`으로 계정에 옮긴다. 다른 탭이나 기기의 비회원 이사는 옮기지 않는다.
- **지금 이사:** 브라우저 탭의 sessionStorage(`jimssak-member-move` / `jimssak-guest-move`)에 저장한다. 이사 기록 상세는 서버 응답을 받은 뒤 이 값을 연 이사로 바꾸고, 그다음에 하단 버튼을 그린다.
- **이사 후 하단 버튼 (`AfterMoveFooter`):** 이사 기록 상세와 SC-16 채팅에서 같다. 버튼은 세 개다.
  - "이사 전 확정 목록 보기": 읽기 전용으로 열고, 닫으면 연 화면으로 돌아간다.
  - "이삿짐 명세서 PDF 받기"
  - "업체 계약서 초안 받기": 최종 업체가 있을 때만 받을 수 있다.
- **탭에만 저장되는 값:** 이사 유형, 직접 추가한 물품, 채팅 메모, 채팅 진행 단계는 서버에 저장하지 않는다. 그래서 다른 탭이나 기기에서 받는 명세서는 다음과 같다.
  - 이사 유형은 최종 계약서 초안의 값으로 채운다. 그것도 없으면 "확인 필요"로 적는다.
  - 직접 추가한 물품과 메모는 빠진다.
- **분석 실패:** 이사 전·후 모두 같은 영상을 다시 분석하지 않는다. "영상 다시 촬영하기"로 촬영 준비 화면에 보낸다.
- **가짜 결과 금지:** 업로드 성공은 분석 성공이 아니다. 예시 결과(`demo`)와 시연용 업체 제안은 화면에 "예시·시연용"으로 표시한다. 예시 분석 결과로는 명세서를 만들지 않는다.

## 알려진 공백

1. **이사 후 비교 작업자 없음:** 백엔드는 비교 작업을 `move_comparisons`에 쌓고 `POST /internal/comparisons/claim`으로 내준다. 하지만 AI 작업자(`ai/service/worker.py`)는 분석 작업(`/internal/analyses`)만 가져간다. 그래서 `ANALYSIS_DEMO`가 꺼진 서버에서는 비교가 10분(`analysis_timeout_seconds`) 뒤 실패한다.
2. **이사 유형·추가 물품·메모 저장 API 없음:** 위 "탭에만 저장되는 값"의 원인이다. 서버에 저장되면 어디서 열어도 같은 명세서를 받을 수 있다.
3. **이사 기록 상세의 채팅 입력칸:** 이사 전 채팅으로 이동하는 바로가기일 뿐, 이사 후 대화를 보내지 않는다.

## 검증 범위

각 흐름 PR에서 다음을 확인한다.
- 320px, 390×844, 큰 모바일 폭에서 하단 버튼과 가로 넘침
- 키보드 입력
- 브라우저 뒤로가기·새로고침
- 오류·빈 상태

화면별 Figma 스크린샷과 실제 렌더링의 텍스트·간격·색·이미지 비율을 대조하고, `npm run check`·`npm run build` 결과를 PR에 적는다. 브라우저나 실기기에서 확인하지 못한 항목은 검증 완료로 표시하지 않는다.
