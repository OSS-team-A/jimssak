# 📦 짐싹 (Jjimsak)

### 이사 준비를 싹, 짐싹!
**주소와 방 영상만 입력하면 물품 목록·크기·예상 견적까지**

짐싹은 원룸 및 소형 이사를 준비하는 1인 가구를 위한 AI 기반 이사 준비 서비스입니다.

사용자가 주소를 입력하고 방을 촬영하면 AI가 영상 속 물품을 인식하고 크기(cm)를 추정해 물품 목록을 자동으로 만듭니다. 사용자가 확인한 목록과 이사 조건으로 이사 유형별 예상 비용을 비교하고, 물품 명세서 PDF와 이사 후 전후 비교까지 지원합니다.

- 저장소: https://github.com/OSS-team-A/jimssak
- API 서버: https://api.kyooo.shop (API 문서: `/docs`)
- 웹 서비스: (배포 주소 추가 예정)

---

## 1. 프로젝트 소개

### 기획 배경

1인 가구의 이사 준비 과정은 번거롭습니다. 이삿짐이 적더라도 이사 유형을 선택하고, 업체마다 견적을 요청하며, 물품의 종류와 수량 및 크기를 직접 입력해야 합니다.

특히 소규모 이사는 방문 견적 없이 비대면으로 계약하는 경우가 있어 물품 목록이나 작업 조건이 명확하지 않으면 추가 비용이나 분쟁이 발생할 수 있습니다.

짐싹은 이러한 문제를 해결하기 위해 **영상 기반 물품 목록 자동 생성과 이사 조건의 체계적인 관리**를 제공합니다.

### 프로젝트 목표

- 영상 분석을 통한 물품 목록 자동 생성
- 물품의 중복 인식 및 누락 최소화
- 물품 수량, 크기, 예상 무게 정보 제공
- 사용자 확인을 통한 정확한 물품 명세서 작성
- 이사 조건을 반영한 업체별 견적 비교
- 합의사항에 기반한 계약서 초안 작성 (후속 과제)
- 이사 전후 물품 상태 확인 지원

### 구현 범위 (2026-12 기준)

| 기능 | 상태 |
|---|---|
| 주소·이사 정보 입력 (주소 검색, 건축물대장, 도로 거리) | 완료 |
| 방 영상 업로드와 AI 분석 작업 (백엔드 ↔ AI 분석기) | 완료 |
| 물품 인식·추적·재등장 연결 (AI 1: YOLO11s-seg, BoT-SORT, DINOv2) | 완료 |
| 물품 크기 추정과 확인 필요 표시 (AI 2: Depth Anything V2, 보정) | 완료 |
| 채팅형 목록 확인·수정, 물품 명세서 PDF | 완료 |
| 이사 유형별 예상 비용 (공개 가격 기준 데모 예상가) | 완료 (업체 실시간 연동 없음) |
| 이사 후 전후 비교 | 백엔드·분석기 완료, 화면 연결 진행 중 |
| LiDAR 촬영 (iOS 촬영 모듈, `capture/ios`) | 구현, 실기기 검증 전 |
| 예상 무게, 계약서 초안 | 미구현 (후속 과제) |

## 2. 주요 기능

### ① 주소 및 이사 정보 입력

- 출발지 및 도착지 주소 입력
- 이사 날짜 설정
- 층수, 엘리베이터 등 건물·이동 조건 확인
- 추가 작업 조건 및 특이사항 입력

### ② AI 기반 물품 자동 인식

사용자가 촬영한 방 영상을 분석하여 주요 가구와 가전제품을 인식합니다.

- YOLO 기반 객체 탐지 및 세그멘테이션
- 영상 프레임별 물품 종류 식별
- 객체 추적을 통한 동일 물품 추적
- 재등장한 물품의 중복 집계 최소화
- 물품 종류별 수량 자동 집계

### ③ 물품 크기 및 무게 추정

- 영상에서 인식한 물품의 크기 추정
- 깊이 추정 및 영상 처리 기술 활용
- 물품별 예상 크기(cm) 제공
- 확인이 필요한 정보는 이유와 함께 별도 표시 (예: 옆면이 충분히 촬영되지 않음)
- 예상 무게는 후속 과제입니다 (명세서에는 "확인 필요"로 표시)

※ 크기 및 무게는 추정값이며 실제 측정값과 차이가 있을 수 있습니다. 정확한 확인이 어려운 정보는 사용자가 직접 수정할 수 있도록 제공합니다.

### ④ 물품 목록 확인 및 수정

AI가 생성한 물품 목록을 사용자가 직접 검토하고 확정합니다.

- 인식된 물품 목록 확인
- 물품별 수량 증가 및 감소
- 누락 물품 직접 추가
- 물품 크기 및 예상 무게 수정
- 분해·조립 필요 여부 확인
- 확인이 필요한 물품 별도 표시

### ⑤ 이사 견적 및 유형 비교

확정된 물품 목록과 이사 조건을 바탕으로 견적을 비교합니다.

- 일반 이사, 반포장 이사, 포장 이사 등 유형 비교
- 공개 가격(아정당, 예스2404) 기준 예상가 비교 — 화면에는 "데모 예상가"로 표시
- 포장 및 운반 작업 범위 확인
- 분해·조립 및 추가 비용 조건 비교

### ⑥ 계약서 초안 작성 (후속 과제)

아직 구현하지 않았습니다. 현재는 확정한 물품 목록을 물품 명세서 PDF로 내려받을 수 있습니다.

- 선택한 업체 및 이사 일정 반영
- 물품 명세와 작업 범위 정리
- 견적 금액 및 추가 비용 조건 기록
- 계약서 초안 PDF 생성
- 사용자와 업체의 최종 확인 지원

### ⑦ 이사 전후 물품 상태 확인

- 이사 후 물품 영상 촬영
- 기존 물품 목록과 비교
- 파손 의심 물품 확인
- 영상에서 확인되지 않은 물품 표시

## 3. 서비스 이용 흐름

```text
① 기본 정보 입력
   └─ 출발지 / 도착지 / 이사 날짜
             ↓
② 방 영상 촬영 및 업로드
             ↓
③ AI 기반 물품 분석
   ├─ 물품 종류 인식
   ├─ 객체 추적 및 중복 제거
   └─ 크기 및 무게 추정
             ↓
④ 물품 목록 확인
   ├─ 수량 수정
   ├─ 누락 물품 추가
   └─ 추정 정보 확인
             ↓
⑤ 이사 조건 확인
   └─ 건물 정보 및 작업 조건
             ↓
⑥ 업체별 견적 및 이사 유형 비교
             ↓
⑦ 물품 명세서 PDF (계약서 초안은 후속 과제)
             ↓
⑧ 이사 후 물품 상태 확인
```

## 4. 기술 스택

| 구분 | 기술 |
|---|---|
| Frontend | React, TypeScript, Vite (Netlify 배포) |
| Backend | Python, FastAPI, PostgreSQL, Docker |
| AI 1 (인식) | PyTorch, Ultralytics YOLO11s-seg, BoT-SORT, DINOv2 재식별 |
| AI 2 (크기) | Depth Anything V2 (Metric Indoor Small), OpenCV, NumPy |
| 촬영 (iOS) | Swift, ARKit (카메라 위치·LiDAR 깊이 기록) |
| 평가 데이터 | ARKitScenes, LVIS, COCO |
| Collaboration | GitHub Issues, Pull Requests, GitHub Actions(CI) |

## 5. 시스템 아키텍처

```text
사용자
  │
  ▼
Frontend (React)
  │
  │ REST API
  ▼
Backend (FastAPI)
  │
  ├── 주소 및 이사 정보 관리
  ├── 영상 업로드 및 분석 요청
  ├── 물품 목록 관리
  ├── 견적 비교
  └── 계약서 초안 생성
  │
  ▼
AI 분석기 (Python, 백엔드와 별도 배포 · GPU 장비에서 실행)
  │  5초마다 대기 중인 분석 작업을 가져가고(claim) 결과를 돌려보냄
  │
  ├── AI 1: YOLO11s-seg 탐지·마스크 → BoT-SORT 추적 → DINOv2 재등장 연결
  ├── 어댑터: AI 1 결과 → 측정 입력 (ai/service/ai1_adapter.py)
  ├── AI 2: Depth Anything V2 깊이 → 여러 시점 결합 → 보정 → 크기 분포·규격
  └── 확인 필요 판단 → 결과(v2.0) 저장
  │
  ▼
분석 결과 반환
  │
  ▼
사용자 검토 및 수정
```

## 6. 프로젝트 디렉터리 구조

프론트엔드, 백엔드, AI를 하나의 GitHub 저장소에서 관리하는 모노레포 구조를 사용합니다.

```text
jimssak/
│
├── frontend/                 # 프론트엔드
│   ├── src/
│   └── package.json
│
├── backend/                  # FastAPI 백엔드
│   ├── app/
│   │   ├── api/
│   │   ├── schemas/
│   │   ├── services/
│   │   └── main.py
│   └── requirements.txt
│
├── ai/                       # AI 분석 모듈
│   ├── measurement/          # AI 2: 크기 추정과 보정
│   ├── service/              # AI 분석기(worker), AI 1 어댑터
│   ├── training/ai1/         # AI 1: 인식·추적·재등장 연결 학습과 추론
│   ├── training/             # 평가 데이터(ARKitScenes) 작업 생성
│   └── tests/
│
├── capture/ios/              # ARKit 촬영 모듈 (카메라 위치·LiDAR 깊이)
├── experiments/              # 크기 추정 실험과 평가 스크립트
├── docs/                     # 프로젝트 문서
├── .github/                  # GitHub 협업 설정
├── .gitignore
├── .env.example              # 루트 환경변수 예시
├── pyproject.toml            # 공통 Python 패키지/개발 의존성
├── CONTRIBUTING.md           # 협업과 저장소 관리자 설정 안내
└── README.md
```

## 7. 설치 및 실행 방법

전체 서비스는 **프론트엔드 → 백엔드(FastAPI + PostgreSQL) → AI 분석기** 세 부분으로 실행합니다.
AI 분석기는 백엔드와 별도 프로세스이며, 없으면 업로드한 영상이 분석 대기 상태로 남습니다.

### 준비

Node.js 24 LTS (`.nvmrc`), Python 3.11 이상, Docker를 사용합니다.
`python3 --version`을 먼저 확인하고, 시스템 Python이 오래되었다면
아래 `python3` 대신 설치된 `python3.12` 등 3.11 이상의 실행 명령을 사용하세요.

```bash
git clone https://github.com/OSS-team-A/jimssak.git
cd jimssak
cp .env.example .env
cp backend/.env.example backend/.env
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev,vision,depth]'
```

Windows PowerShell에서는 `Copy-Item .env.example .env`,
`python -m venv .venv`, `.venv\Scripts\Activate.ps1`을 사용합니다.
시스템 Python에서 `externally-managed-environment` 오류가 나면 가상환경이 켜지지 않은 것입니다.

### 백엔드 실행 (저장소 루트)

```bash
docker compose up -d db
python -m uvicorn backend.app.main:app --reload --port 8000
```

- 상태: http://localhost:8000/health , API 문서: http://localhost:8000/docs
- 설정은 `backend/.env`에 넣습니다. 키가 비어 있으면 해당 기능만 꺼지고 나머지는 동작합니다.

| 변수 | 용도 | 비어 있으면 |
|---|---|---|
| `DATABASE_URL` | PostgreSQL 주소 (기본값이 위 DB와 맞음) | — |
| `ANALYSIS_WORKER_KEY` | AI 분석기 인증 키 (분석기와 같은 값) | 분석기 연결 꺼짐 |
| `ANALYSIS_DEMO` | `true`면 분석기 없이 고정 샘플 결과 | — |
| `ADDRESS_SEARCH_API_KEY` | 주소 검색 (행정안전부) | 주소 검색 503 |
| `DATA_GO_KR_SERVICE_KEY` | 건축물대장 조회 | 건물 조회 건너뜀 |
| `KAKAO_REST_API_KEY` | 좌표·도로 거리 | 거리 계산 실패로 기록 |
| `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` | 채팅형 목록 확인 | 채팅 제안 꺼짐 |

### 프론트엔드 실행 (새 터미널)

```bash
cd frontend
npm ci
npm run dev
```

http://localhost:5173 에서 접속합니다. 프론트엔드는 루트 `.env`의 `VITE_API_BASE_URL`을 사용합니다
(로컬 백엔드는 `http://localhost:8000`). 환경변수 변경 후 앱을 재시작하세요. VITE_ 변수는 브라우저에 공개됩니다.

### AI 분석기 실행 (새 터미널, 저장소 루트)

가중치는 Git이 아니라 GitHub Release로 받습니다.

```bash
# AI 2 깊이 모델 (Depth Anything V2 Metric Indoor Small, Apache-2.0)
gh release download depth-anything-v2-metric-indoor-small -R OSS-team-A/jimssak \
    -D outputs/depth-checkpoints/depth-anything-v2
# AI 1 인식 모델과 의존성
gh release download ai1-weights-standard-20261125 -R OSS-team-A/jimssak \
    -p "B1_yolo11s-seg_best.pt" -p "SHA256SUMS.txt" -D weights
python -m pip install -r ai/training/ai1/requirements.txt

# 백엔드와 같은 ANALYSIS_WORKER_KEY로 실행
JIMSSAK_AI1_WEIGHTS=weights/B1_yolo11s-seg_best.pt JIMSSAK_AI1_DEVICE=cpu \
ANALYSIS_WORKER_KEY=비밀키 \
python -m ai.service.worker --server http://localhost:8000 \
    --recognizer ai.service.ai1_adapter:recognize --device auto
```

- `JIMSSAK_AI1_DEVICE`는 `cpu` 또는 `cuda:0`입니다(AI 1은 `mps`를 받지 않습니다).
  깊이 모델은 `--device auto`로 맥 GPU(mps)·CUDA·CPU 중 가능한 것을 씁니다.
- AI 1 없이 흐름만 확인하려면 `--recognizer` 대신 `--prepared-job <측정 작업 JSON>`을 씁니다.
- 자세한 내용: [AI 분석기](docs/ai-worker.md), [AI 1 → AI 2 연결 규칙](docs/ai1-handoff-for-ai2.md)

### 테스트와 검사

```bash
ruff check ai backend
pytest -q              # 백엔드 테스트는 docker compose의 DB가 떠 있어야 합니다
cd frontend
npm run check
npm run build
```

Python 의존성은 호환 범위 지정이며 완전한 lock 파일은 없습니다.
프론트엔드는 커밋한 package-lock.json과 `npm ci`를 사용합니다.
GitHub Actions(`.github/workflows/ci.yml`)가 PR마다 같은 검사를 실행합니다.

### 공통 규격과 협업

- [크기 추정 첫 실험](docs/measurement-start.md)
- [AI 데이터 규격](docs/ai-contract.md), [샘플 JSON](docs/examples/demo-analysis.json)
- [협업 및 main 보호 설정](CONTRIBUTING.md)
- [최초 Issue 작업 목록](docs/first-tasks.md)
- `.github/ISSUE_TEMPLATE/`: 기능/버그 양식
- `.github/PULL_REQUEST_TEMPLATE.md`: PR 양식
- `.github/workflows/ci.yml`: 프론트 검사/빌드, Python 린트/테스트

## 8. 팀원 및 역할

| 이름 | GitHub | 담당 | 주요 결과물 |
|---|---|---|---|
| 김세진 | [@onlyvalue](https://github.com/onlyvalue) | Frontend | 서비스 화면 전체 흐름, 채팅형 목록 검토, 물품 명세서 PDF, Netlify 배포 |
| 구교현 | [@khxxn](https://github.com/khxxn) | Backend | FastAPI·PostgreSQL, 인증·이사 기록 API, 분석 작업 대기열, 예상 견적·이사 후 비교 API |
| 임수빈 | [@lsoobin](https://github.com/lsoobin) | AI 1 | YOLO11 세그멘테이션 학습(23종), BoT-SORT 추적, DINOv2 재등장 연결, 학습·평가 파이프라인 |
| 최선우 | [@seonwoochoi24](https://github.com/seonwoochoi24) | AI 2 | 깊이 기반 크기 측정, 모델 비교·보정·크기 분포, AI 분석기(worker), AI 1 → AI 2 어댑터, iOS 촬영 모듈 |

## 9. GitHub 협업 규칙

### 브랜치 전략

`main` 브랜치를 기준으로 기능별 브랜치를 생성합니다.

```text
main
├── feat/frontend
├── feat/backend
├── feat/ai-detection
└── feat/ai-measurement
```

### Commit Convention

| 유형 | 설명 |
|---|---|
| feat | 새로운 기능 추가 |
| fix | 버그 수정 |
| refactor | 코드 리팩터링 |
| docs | 문서 작성 및 수정 |
| test | 테스트 코드 작성 |
| chore | 환경 설정 및 기타 작업 |

예시:

```text
feat: YOLO 기반 물품 탐지 기능 구현
feat: 물품 중복 인식 방지 로직 추가
feat: 영상 업로드 API 구현
fix: 물품 수량 집계 오류 수정
docs: README 프로젝트 구조 수정
```

### Issues 및 Pull Requests

- 개발 작업은 GitHub Issue로 관리합니다.
- 작업별 담당자를 지정합니다.
- 기능 구현 시 별도 브랜치를 생성합니다.
- 작업 완료 후 Pull Request를 작성합니다.
- 코드 리뷰 및 확인 후 `main` 브랜치에 병합합니다.

## 10. 검증 결과

학습·튜닝에 쓰지 않은 데이터로 확인했습니다. 자세한 조건과 재현 방법은 각 문서에 있습니다.

| 항목 | 조건 | 기대 결과 | 실제 결과 | 문서 |
|---|---|---|---|---|
| 물품 인식 | LVIS 테스트 954장, 23종 | 학습 전보다 향상 | mask mAP50-95 0.143 → 0.371 | [AI 1 학습](docs/ai1-training-pipeline.md) |
| 같은 물품 중복 집계 | 합성 카메라 영상 40편 | 중복 감소 | 49 → 20건 (잘못된 병합 3 → 4건) | [AI 1 전달 문서](docs/ai1-handoff-for-ai2.md) |
| 깊이 모델 선택 | 같은 입력에서 3종 비교 | 가장 낮은 오차 | DAv2 8.36 / Depth Pro 10.07 / ZoeDepth 11.48cm | [깊이 모델 비교](docs/depth-model-comparison.md) |
| 크기 (일반 영상, 서비스 조건) | 개발용 장면 200개, 방 하나씩 빼고 채점 | 보정 전보다 감소 | 평균 오차 27.9 → **10.8cm** | [크기 보정](docs/size-calibration.md) |
| 크기 (ARKit 촬영) | 같은 조건 | 일반 영상보다 낮음 | 9.2cm | [크기 보정](docs/size-calibration.md) |
| AI 1 마스크로 크기 | 재생 영상 40개 (256×192) | 정답 마스크와 비슷 | 인식 46%, 찾은 가구는 오차 +0.7cm | [end-to-end](docs/ai1-end-to-end.md) |
| 전체 연결 | 실제 장면 영상 13.6초, 가구 3개 | 업로드 → 분석 → 저장 | CPU 36초 완료, 의자 48×41×73 (실제 43×38×76) | [AI 분석기](docs/ai-worker.md) |

남은 한계: 크기 평균 오차 약 11cm, 저화질 공개 데이터에서 의자·테이블 인식이 약함,
실제 이사 전후 영상과 손상 판별 성능은 아직 측정하지 않음.

## 11. 오픈소스, 데이터, AI 도구 활용

| 이름 | 용도 | 라이선스 |
|---|---|---|
| [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) | 물품 탐지·세그멘테이션, BoT-SORT 추적 | AGPL-3.0 |
| [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) (Metric Indoor Small) | 깊이 추정 | Apache-2.0 |
| [DINOv2](https://github.com/facebookresearch/dinov2) | 재등장 물품 재식별 | Apache-2.0 |
| [Hugging Face Transformers](https://github.com/huggingface/transformers) | 깊이 모델 실행 | Apache-2.0 |
| [ARKitScenes](https://github.com/apple/ARKitScenes) | 크기 추정 평가·보정 데이터 | ARKitScenes 저장소의 라이선스 약관 (내려받을 때 동의) |
| [LVIS](https://www.lvisdataset.org/), [COCO](https://cocodataset.org/) | 인식 모델 학습·평가 | CC BY 4.0 (주석) |

- 가중치는 Git이 아니라 GitHub Release로 공유합니다. 깊이 모델 Release에는 원본 라이선스 파일(Apache-2.0)을 함께 올렸습니다.
- 평가 데이터 원본과 개인 방 영상은 저장소에 올리지 않습니다.
- AI 도구: 코드 작성·리뷰·문서화에 Claude Code를 사용했습니다(해당 커밋에 `Co-Authored-By: Claude` 표기).

## 12. 시연 영상 및 실행 화면

다음 자료를 추가할 예정입니다.

- 서비스 메인 화면
- 방 영상 업로드 화면
- AI 물품 인식 결과
- 물품 목록 확인 및 수정 화면
- 이사 유형별 예상 비용 화면, 물품 명세서 PDF
- 이사 후 전후 비교 화면
- 서비스 시연 영상

---

### 이사 준비를 싹, 짐싹!

**방 촬영으로 시작하는 간편한 이사 준비**

짐싹은 영상 기반 물품 인식과 사용자 확인을 통해 이사 준비 과정의 정보 누락과 반복적인 작성 부담을 줄이고자 합니다.
