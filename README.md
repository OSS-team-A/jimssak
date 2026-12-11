# 📦 짐싹 (Jimssak)

### 이사 준비를 싹, 짐싹!
**방 영상 하나로 물품 목록·크기·예상 견적까지**

짐싹은 원룸·소형 이사를 준비하는 1인 가구를 위한 AI 이사 준비 서비스입니다.
방을 한 바퀴 촬영하면 **짐스캐너(AI 1)** 가 영상 속 가구·가전을 찾아 하나로 묶고,
**짐줄자(AI 2)** 가 크기(cm)를 추정해 물품 목록을 만듭니다. 사용자가 확인한 목록과 이사 조건으로
이사 유형별 예상 비용을 비교하고, 물품 명세서 PDF와 이사 후 전후 비교를 지원합니다.

- 저장소: https://github.com/OSS-team-A/jimssak
- API 서버: https://api.kyooo.shop (API 문서: `/docs`)
- 웹 서비스: https://jimssak.netlify.app/

---

## 목차

1. [문제와 차별점](#1-문제와-차별점)
2. [주요 기능과 구현 범위](#2-주요-기능과-구현-범위)
3. [시스템 설계](#3-시스템-설계)
4. [기술 스택](#4-기술-스택)
5. [설치 및 실행 방법](#5-설치-및-실행-방법)
6. [검증 결과](#6-검증-결과)
7. [개발 중 문제와 해결](#7-개발-중-문제와-해결)
8. [남은 한계와 개선 방향](#8-남은-한계와-개선-방향)
9. [프로젝트 디렉터리 구조](#9-프로젝트-디렉터리-구조)
10. [팀원 및 역할](#10-팀원-및-역할)
11. [GitHub 협업 규칙](#11-github-협업-규칙)
12. [오픈소스, 데이터, AI 도구 활용](#12-오픈소스-데이터-ai-도구-활용)
13. [라이선스](#13-라이선스)

---

## 1. 문제와 차별점

### 대상 사용자와 문제

- **대상**: 짐이 적어 비대면으로 견적을 받는 원룸·소형 이사 1인 가구
- **반복 입력**: 업체·앱마다 물품 종류·수량·크기를 처음부터 다시 입력해야 합니다.
- **견적 조건 불일치**: 같은 짐이라도 전달한 정보가 업체마다 달라 견적 기준이 제각각입니다.
- **분쟁 근거 부족**: 비대면 계약은 물품 목록·작업 조건이 불명확해 추가 비용·파손 분쟁이 생기기 쉽습니다.

### 기존 서비스와 비교

| 비교 항목 | 기존 이사 앱 (짐싸, 짐샷 등) | 짐싹 |
|---|---|---|
| 입력 방식 | 정보 직접 입력 + 사진으로 견적 | **방 영상 촬영** |
| 물품 목록·크기 | 하나씩 직접 입력 | **영상에서 목록·크기 추정** |
| 사용자 확인 | 없음 | **확인 필요 항목과 이유 표시** |
| 이사 전후 비교 | 없음 | **같은 물품 목록으로 비교** |
| 정보 수정 | 직접 다시 입력 | **채팅으로 말하면 바로 반영** |

## 2. 주요 기능과 구현 범위

| 기능 | 내용 | 상태 (2026-12 기준) |
|---|---|---|
| 주소·이사 정보 입력 | 주소 검색, 건축물대장(층수·엘리베이터), 카카오 도로 거리 | 완료 |
| 영상 업로드·분석 작업 | 백엔드가 작업을 만들고 GPU 분석기가 가져가 처리 | 완료 |
| 물품 인식 (짐스캐너) | 탐지·윤곽 → 프레임 추적 → 재등장 연결 → 물품 확정 | 완료 |
| 크기 추정 (짐줄자) | 깊이 → 카메라 위치 → 3D 점 → 시점 결합 → 트리 보정 → 크기 범위 | 완료 |
| 확인 필요 표시 | 시점 부족·못 잰 치수·일반 크기 범위 밖이면 이유와 함께 표시 | 완료 |
| 목록 확인·수정 | 수량·누락 물품·크기 수정, 채팅(LLM)으로 수정 | 완료 |
| 예상 견적 | 공개 요금표(아정당·예스2404) 기준 일반·반포장·포장 예상가 ("데모 예상가"로 표시) | 완료 (업체 실시간 연동 없음) |
| 물품 명세서 PDF | 확정한 목록과 이사 조건을 A4 PDF로 | 완료 |
| 이사 후 전후 비교 | 이사 후 영상과 기존 목록 비교 | 완료 |
| iOS 촬영 모듈 | ARKit 카메라 위치·LiDAR 깊이 기록 (`capture/ios`) | 구현, 실기기 검증 전 |
| 계약서 초안 | 고른 업체 제안으로 초안 작성, 최종 업체 확정 | 완료 |
| 예상 무게 | - | 미구현 (후속 과제, 명세서에는 "확인 필요"로 표시) |

※ 크기는 추정값이며 실제와 차이가 있을 수 있습니다. 확인이 어려운 값은 사용자가 직접 수정할 수 있습니다.

### 서비스 이용 흐름

```text
① 주소·이사 날짜 입력
② 방 영상 촬영·업로드
③ AI 분석: 짐스캐너(인식·중복 제거) → 짐줄자(크기 추정·확인 필요 판단)
④ 물품 목록 확인 (수량 수정, 누락 추가, 채팅으로 수정)
⑤ 이사 유형별 예상 견적 비교
⑥ 물품 명세서 PDF
⑦ 이사 후 전후 비교
```

## 3. 시스템 설계

### 시스템 아키텍처

```text
사용자 ──영상 업로드──▶ 웹(React) ──REST API──▶ 백엔드(FastAPI · PostgreSQL)
                                                  │  ▲
                                   작업 전달(5초마다 확인) │  │ 결과 저장
                                                  ▼  │
                                           GPU 분석기 (Python, 별도 배포)
                                                  │
     ┌────────────────────────────────────────────┴───────────────────────────────┐
     │ 짐스캐너 (AI 1 · 물품 인식)                                                  │
     │  01 탐지·윤곽 (YOLO11-seg) → 02 프레임 추적 (BoT-SORT)                        │
     │  → 03 재등장 연결 (DINOv2 + 학습 헤드) → 04 물품 확정 (규칙·신뢰도)            │
     └────────────────────────────────────────────┬───────────────────────────────┘
                                 물품 ID + 여러 장면의 윤곽 (ai/service/ai1_adapter.py)
     ┌────────────────────────────────────────────┴───────────────────────────────┐
     │ 짐줄자 (AI 2 · 크기 측정)                                                    │
     │  01 깊이 (Depth Anything V2) → 02 카메라 위치 (OpenCV PnP) → 03 3D 점         │
     │  → 04 시점 결합 (이상치 제거) → 05 트리 보정 (scikit-learn) → 06 크기 범위    │
     │  → 확인 필요 판단 → 결과(v2.0)                                               │
     └────────────────────────────────────────────────────────────────────────────┘
```

- 백엔드는 이사 정보·물품 목록·견적을 관리하고, 외부 API(주소 검색·건축물대장·카카오·LLM)를 호출합니다.
- 영상 분석은 오래 걸리므로 백엔드와 분리된 GPU 분석기가 대기 중인 작업을 가져가(claim) 처리하고 결과를 돌려보냅니다.
- 예상 견적: 물품 부피 → 1톤 차량 수(10㎥마다 1대), 도로 거리 → 운송비, 층수·엘리베이터 → 사다리차 비용,
  주말·월말·공휴일·손 없는 날 → 할증을 공개 요금표에 적용합니다.

### 직접 학습한 부분과 가져다 쓴 모델

| 단계 | 직접 학습 | 가져다 씀 (공개 모델 그대로) / 학습 없음 |
|---|---|---|
| 짐스캐너 | 01 탐지 모델 (이사 물품 23종 파인튜닝), 03 재등장 헤드 | BoT-SORT, DINOv2 |
| 짐줄자 | 05 트리 보정 (그래디언트 부스팅) | Depth Anything V2 · 02~04 기하 계산·규칙 · 06 크기 분포(통계) |

### 제약과 기술 선택 이유

| 제약 | 선택 | 근거 |
|---|---|---|
| **데이터**: 가구 크기 정답 데이터가 적음 | ARKitScenes 실측 3D 상자로 학습·검증, 깊이 모델은 그대로 두고 가벼운 보정 모델만 학습 | 깊이 모델 파인튜닝 시 가로 오차 30.4 → 68.6cm로 악화 ([실험 기록](docs/multiview-depth-experiment.md)) |
| **실행환경**: 웹·일반 영상이라 카메라 위치·깊이 센서 없음 | 영상에서 카메라 위치 계산 (OpenCV), 단안 깊이 모델 | 깊이 모델 3종 비교: DAv2 8.36 / Depth Pro 10.07 / ZoeDepth 11.48cm |
| **자원**: GPU 1장 | 작은 탐지 모델 (YOLO11s/m-seg), 깊이 모델 Small | 탐지 학습 49분 (YOLO11s-seg, RTX PRO 4500 1장) |
| **시간**: 영상 분석이 오래 걸리고 개발 기간이 짧음 | 분석을 별도 GPU 작업으로 분리, 백엔드는 AI와 같은 Python(FastAPI) | 분석 중에도 서버가 바로 응답, 분석 결과 형식(`AnalysisResultV2`) 공유 |

### 짐줄자 보정 모델 학습 방법

- **데이터**: ARKitScenes 실제 방 258곳의 영상을 짐줄자로 재고 정답 3D 상자와 짝지어 치수 1,356개를 만들었습니다.
- **입력**: 품목, 치수 종류(가로·앞뒤·높이), 세 치수 측정값, 본 장면 수, 측정 방식
- **목표**: `log(정답 ÷ 측정값)` (몇 배 틀렸는지)의 제곱오차 최소화
- **모델**: scikit-learn `HistGradientBoostingRegressor` (트리 300개, 깊이 3, 학습률 0.05). 학습된 트리는 JSON으로 저장해 서비스에서는 NumPy만으로 실행합니다.
- **검증**: 방 단위 5묶음 교차검증. 같은 방의 가구가 학습과 평가에 섞이지 않습니다. 트리 150개 이후로는 처음 보는 방의 오차가 줄지 않습니다([학습 곡선](experiments/size-estimation/results/learning-curve.json)).
- 코드: [`ai/measurement/learned_correction.py`](ai/measurement/learned_correction.py) · 학습 데이터·학습 곡선·품목별 오차: [`docs/size-calibration.md`](docs/size-calibration.md#학습형-보정-일반-영상)
- 처음부터 다시 학습하기(ARKitScenes 내려받기부터): [`docs/size-calibration.md`](docs/size-calibration.md#처음부터-다시-학습하기)

## 4. 기술 스택

| 구분 | 기술 |
|---|---|
| Frontend | React 19, TypeScript, Vite (Netlify 배포) |
| Backend | Python, FastAPI, PostgreSQL, Docker |
| 짐스캐너 (AI 1) | PyTorch, Ultralytics YOLO11-seg, BoT-SORT, DINOv2 재식별 |
| 짐줄자 (AI 2) | Depth Anything V2 (Metric Indoor Small), OpenCV, NumPy, scikit-learn |
| 외부 API | 행정안전부 주소 검색, 공공데이터포털 건축물대장, 카카오 로컬·길찾기, LLM API |
| 촬영 (iOS) | Swift, ARKit (카메라 위치·LiDAR 깊이 기록) |
| 학습·평가 데이터 | ARKitScenes, LVIS, COCO, ABO |
| Collaboration | GitHub Issues, Pull Requests, GitHub Actions (CI) |

## 5. 설치 및 실행 방법

전체 서비스는 **프론트엔드 → 백엔드(FastAPI + PostgreSQL) → AI 분석기** 세 부분으로 실행합니다.
AI 분석기는 백엔드와 별도 프로세스이며, 없으면 업로드한 영상이 분석 대기 상태로 남습니다.

### 개발 환경

| 항목 | 버전 |
|---|---|
| Node.js | 24 LTS (`.nvmrc`) |
| Python | 3.11 이상 |
| Docker | Docker Compose (PostgreSQL 실행용) |
| AI 분석기 | CUDA GPU 권장. CPU로도 실행 가능(느림), 깊이 모델은 맥 GPU(mps)도 지원 |

`python3 --version`을 먼저 확인하고, 시스템 Python이 오래되었다면
아래 `python3` 대신 설치된 `python3.12` 등 3.11 이상의 실행 명령을 사용하세요.

### 준비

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
| `CORS_ORIGINS` | API를 부를 수 있는 프론트엔드 주소 (JSON 배열, 끝에 `/` 없이). 서버에는 배포한 프론트 주소를 추가 | `localhost:5173`, `127.0.0.1:5173`만 허용 |
| `DATABASE_URL` | PostgreSQL 주소 (기본값이 위 DB와 맞음) | — |
| `ANALYSIS_WORKER_KEY` | AI 분석기 인증 키 (분석기와 같은 값) | 분석기 연결 꺼짐 |
| `ANALYSIS_DEMO` | `true`면 분석기 없이 고정 샘플 결과 | — |
| `ADDRESS_SEARCH_API_KEY` | 주소 검색 (행정안전부) | 주소 검색 503 |
| `DATA_GO_KR_SERVICE_KEY` | 건축물대장 조회 | 건물 조회 건너뜀 |
| `KAKAO_REST_API_KEY` | 좌표·도로 거리 | 거리 계산 실패로 기록 |
| `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` | 채팅형 목록 확인 | 채팅 제안 꺼짐 |
| `OFFERS_DEMO` | `true`면 견적 요청에 데모 업체 3곳이 몇 초 뒤 답함 (`"demo": true` 표시) | — |
| `VENDOR_API_KEY` | 업체가 견적을 보내는 내부 API(`X-Vendor-Key`) 인증 키 | 업체 연동 503 |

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
# 짐줄자 깊이 모델 (Depth Anything V2 Metric Indoor Small, Apache-2.0)
gh release download depth-anything-v2-metric-indoor-small -R OSS-team-A/jimssak \
    -D outputs/depth-checkpoints/depth-anything-v2
# 짐스캐너 인식 모델과 의존성
gh release download ai1-weights-standard-20261125 -R OSS-team-A/jimssak \
    -p "B1_yolo11s-seg_best.pt" -p "SHA256SUMS.txt" -D weights
python -m pip install -r ai/training/ai1/requirements.txt

# 백엔드와 같은 ANALYSIS_WORKER_KEY로 실행
JIMSSAK_AI1_WEIGHTS=weights/B1_yolo11s-seg_best.pt JIMSSAK_AI1_DEVICE=cpu \
ANALYSIS_WORKER_KEY=비밀키 \
python -m ai.service.worker --server http://localhost:8000 \
    --recognizer ai.service.ai1_adapter:recognize --device auto
```

- `JIMSSAK_AI1_DEVICE`는 `cpu` 또는 `cuda:0`입니다(짐스캐너는 `mps`를 받지 않습니다).
  깊이 모델은 `--device auto`로 맥 GPU(mps)·CUDA·CPU 중 가능한 것을 씁니다.
- 짐스캐너 없이 흐름만 확인하려면 `--recognizer` 대신 `--prepared-job <측정 작업 JSON>`을 씁니다.
- 더 많이 학습한 짐스캐너 가중치(24종, YOLO11m-seg 등)는 [`ai1-weights-max4`](https://github.com/OSS-team-A/jimssak/releases/tag/ai1-weights-max4),
  학습 데이터 목록·라벨과 손상 비교 세트는 [`ai1-open-data`](https://github.com/OSS-team-A/jimssak/releases/tag/ai1-open-data)에 있습니다.
  출처·라이선스·다시 만드는 방법: [짐스캐너 데이터셋](ai/training/ai1/docs/datasets.md)
- 공개 Release의 짐스캐너 가중치는 재현용 기본 모델(YOLO11s-seg, standard)입니다. 시연 서버는 추가 학습한 가중치를 쓰며,
  윈도우 GPU PC 배포 묶음은 [`ai/training/ai1/deploy/windows_worker/`](ai/training/ai1/deploy/windows_worker/)에 있습니다.
- 자세한 내용: [AI 분석기](docs/ai-worker.md), [짐스캐너 → 짐줄자 연결 규칙](docs/ai1-handoff-for-ai2.md)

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

## 6. 검증 결과

학습·튜닝에 쓰지 않은 데이터로 확인했습니다. 자세한 조건과 재현 방법은 각 문서에 있습니다.

| 항목 | 입력·환경 | 기대 결과 | 실제 결과 | 문서 |
|---|---|---|---|---|
| 물품 인식 (짐스캐너) | LVIS 테스트 954장, 23종 | 학습 전보다 향상 | mask mAP50-95 0.143 → 0.371 (YOLO11s-seg) | [AI 1 학습](docs/ai1-training-pipeline.md) |
| 같은 물품 중복 집계 | 합성 카메라 영상 40편 | 중복 감소 | 49 → 20건 (잘못된 병합 3 → 4건) | [AI 1 학습](docs/ai1-training-pipeline.md) |
| 깊이 모델 선택 | ARKitScenes 실제 촬영 6건, 치수 18개, 같은 입력에서 3종 비교 | 가장 낮은 오차 선택 | DAv2 8.36 / Depth Pro 10.07 / ZoeDepth 11.48cm | [깊이 모델 비교](docs/depth-model-comparison.md) |
| 깊이 모델 파인튜닝 | ARKitScenes 센서 깊이로 추가 학습, 학습에 안 쓴 방의 가구 3개 | 기존 방식보다 감소 | 가로 30.4 → 68.6 / 앞뒤 7.5 → 27.8 / 높이 15.0 → 7.0cm (채택 안 함) | [다시점 깊이 실험](docs/multiview-depth-experiment.md) |
| 크기 (일반 영상, 서비스 조건) | 개발용 장면 200개(방 75곳, 치수 504개), 방 하나씩 빼고 채점 | 보정 전보다 감소 | 평균 오차 27.9 → **10.8cm**, 중앙값 7.0cm (평균 상대오차 약 18%) | [크기 보정](docs/size-calibration.md), [크기 분포](docs/size-prior.md) |
| 크기 (ARKit 촬영) | 같은 조건 | 일반 영상보다 낮음 | 9.2cm | [크기 분포](docs/size-prior.md) |
| 짐스캐너 마스크로 크기 | 재생 영상 40개 (256×192) | 정답 마스크와 비슷 | 스툴·소파는 대부분 인식, 의자·테이블 인식 약함. 찾은 가구는 오차 +0.7cm | [end-to-end](docs/ai1-end-to-end.md) |
| 전체 연결 | 실제 장면 영상 13.6초, 가구 3개 | 업로드 → 분석 → 저장 | CPU 36초 완료, 의자 48×41×73 (실제 43×38×76) | [AI 분석기](docs/ai-worker.md) |
| 실제 방 영상 (시연) | 아이폰 일반 촬영 29초, 가구 8개 (줄자 실측) | 평균 오차 10cm 안팎 | 잰 치수 21개 평균 14.8cm, 중앙값 10.5cm. 행거 앞뒤 +80cm, 부엌 선반 측정 실패 | 아래 7장 |

- 실제 방 영상의 짐스캐너 인식은 시연 영상 프레임을 일부 학습에 쓴 모델(max6) 결과라 일반 인식 성능으로 보지 않습니다.
  짐줄자(크기)는 이 영상을 학습에 쓰지 않았습니다. 최종값 중 책상·냉장고·책장·침대는 규격·카탈로그 크기로 보정된 값입니다.

## 7. 개발 중 문제와 해결

| 문제 | 원인 | 해결 | 결과 |
|---|---|---|---|
| 74cm 테이블을 128.9cm로 잼 | 깊이가 잘못 잡힌 점 몇 개가 테이블 끝을 늘림 | 여러 장면에서 위치가 안 맞는 점(깊이 이상치, 다른 장면의 윤곽 밖으로 나가는 점)을 버림 | 128.9 → 87.8cm |
| 깊이 모델 파인튜닝이 오히려 나빠짐 | 크기 정답 데이터(가구 166~353개)가 깊이 모델을 다시 학습하기엔 적음. 데이터를 2배로 늘려도 그대로 | 깊이 모델은 그대로 두고 뒤에 보정 모델(트리)만 학습 | 일반 영상 27.9 → 10.8cm |
| 주소 공공 API가 가끔 6초 뒤에야 오류를 줌 | 기다리다 시간이 끝나 다시 시도할 여유가 없음 | 2초 안에 답이 없으면 끊고 다시 시도, 최대 3번 | 조회 성공 10/12 → 12/12 |
| 실제 방 영상에서 크기 오차가 큼 | 빠른 촬영으로 카메라 추적이 끊겨 여러 시점 결합이 동작하지 않음(한 장면 깊이에 의존), 큰 가구가 화면에 다 들어오지 않음, 행거처럼 뚫린 물건은 뒤 배경이 섞임 | 시점 부족·일반 범위 밖이면 "확인 필요"와 이유를 표시해 사용자가 고치게 함 | 근본 개선은 8장 참고 |

## 8. 남은 한계와 개선 방향

| 한계 | 개선 방향 |
|---|---|
| 일반 영상 크기 오차(공개 데이터 평균 10.8cm, 실제 방 영상 14.8cm), 큰 가구·뚫린 가구·앞뒤 길이가 약함 | iOS 촬영 모듈로 ARKit 카메라 위치·LiDAR 깊이 연결, 촬영 가이드(천천히·가구 전체가 보이게) 강화 |
| 보정 모델 학습 데이터(ARKitScenes, 저해상도·정답 상자 마스크)와 실제 촬영 영상의 차이 | 실제 방 영상과 짐스캐너 마스크로 측정한 데이터로 다시 학습 |
| 규격이 없는 가구는 카탈로그 보정이 평균값으로 끌어당김 | 카탈로그는 규격품(침대·냉장고·세탁기 등)에만 쓰고 나머지는 확인 필요 표시로 전환 |
| 의자·테이블 인식이 약함 | 실제 방 영상으로 재학습 |
| 예상 견적은 공개 요금표 기준 예상가 | 실제 이사업체 연결 |
| 실제 이사 전후 영상·손상 판별 성능 미측정, 예상 무게 미구현 | 실제 이사 전후 영상으로 검증, 후속 구현 |

## 9. 프로젝트 디렉터리 구조

프론트엔드, 백엔드, AI를 하나의 GitHub 저장소에서 관리하는 모노레포 구조입니다.

```text
jimssak/
├── frontend/                 # 웹 (React · TypeScript · Vite)
├── backend/                  # FastAPI 백엔드
│   └── app/ (api · schemas · services · main.py)
├── ai/                       # AI 분석 모듈
│   ├── measurement/          # 짐줄자: 크기 추정·보정·크기 분포·확인 필요 판단
│   ├── service/              # AI 분석기(worker), 짐스캐너 어댑터
│   ├── training/ai1/         # 짐스캐너: 인식·추적·재등장 연결 학습과 추론, GPU PC 배포 묶음
│   ├── training/             # 평가 데이터(ARKitScenes) 작업 생성
│   └── tests/
├── capture/ios/              # iOS 촬영 모듈 (ARKit 카메라 위치·LiDAR 깊이)
├── experiments/              # 크기 추정 실험과 평가 스크립트
├── docs/                     # 프로젝트 문서
├── .github/                  # Issue·PR 양식, CI
├── .env.example              # 루트 환경변수 예시
├── pyproject.toml            # 공통 Python 패키지/개발 의존성
├── CONTRIBUTING.md           # 협업과 저장소 관리자 설정 안내
└── README.md
```

## 10. 팀원 및 역할

| 이름 | GitHub | 담당 | 주요 결과물 |
|---|---|---|---|
| 김세진 | [@onlyvalue](https://github.com/onlyvalue) | Frontend | 서비스 화면 전체 흐름, 채팅형 목록 검토, 물품 명세서 PDF, Netlify 배포 |
| 구교현 | [@khxxn](https://github.com/khxxn) | Backend | FastAPI·PostgreSQL, 인증·이사 기록 API, 분석 작업 대기열, 예상 견적·이사 후 비교 API |
| 임수빈 | [@lsoobin](https://github.com/lsoobin) | 짐스캐너 (AI 1) | YOLO11 세그멘테이션 학습(23종), BoT-SORT 추적, DINOv2 재등장 연결, 학습·평가 파이프라인 |
| 최선우 | [@seonwoochoi24](https://github.com/seonwoochoi24) | 짐줄자 (AI 2) | 깊이 기반 크기 측정, 모델 비교·보정·크기 분포, AI 분석기(worker), 짐스캐너 → 짐줄자 어댑터, iOS 촬영 모듈 |

## 11. GitHub 협업 규칙

- `main` 브랜치를 기준으로 기능별 브랜치(`feat/…`, `fix/…`)를 만들고 Pull Request로 병합합니다.
- 개발 작업은 GitHub Issue로 관리하고 담당자를 지정합니다.
- 커밋 메시지: `feat`(기능) · `fix`(버그) · `refactor` · `docs` · `test` · `chore`
  - 예: `feat: YOLO 기반 물품 탐지 기능 구현`, `fix: 물품 수량 집계 오류 수정`
- PR마다 GitHub Actions가 프론트 검사·빌드와 Python 린트·테스트를 실행합니다.
- 양식: `.github/ISSUE_TEMPLATE/`, `.github/PULL_REQUEST_TEMPLATE.md` · 자세한 내용: [CONTRIBUTING.md](CONTRIBUTING.md)

## 12. 오픈소스, 데이터, AI 도구 활용

| 이름 | 용도 | 라이선스 |
|---|---|---|
| [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) | 물품 탐지·세그멘테이션, BoT-SORT 추적 | AGPL-3.0 |
| [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) (Metric Indoor Small) | 깊이 추정 | Apache-2.0 |
| [DINOv2](https://github.com/facebookresearch/dinov2) | 재등장 물품 재식별 | Apache-2.0 |
| [Hugging Face Transformers](https://github.com/huggingface/transformers) | 깊이 모델 실행 | Apache-2.0 |
| [PyTorch](https://github.com/pytorch/pytorch) | 모델 학습·추론 | BSD-3-Clause |
| [scikit-learn](https://github.com/scikit-learn/scikit-learn) | 크기 보정 모델(그래디언트 부스팅) 학습 | BSD-3-Clause |
| [OpenCV](https://github.com/opencv/opencv) | 카메라 위치 계산(PnP), 영상 처리 | Apache-2.0 |
| [ARKitScenes](https://github.com/apple/ARKitScenes) | 크기 보정 학습·평가 데이터 | ARKitScenes 저장소의 라이선스 약관 (내려받을 때 동의) |
| [LVIS](https://www.lvisdataset.org/), [COCO](https://cocodataset.org/) | 인식 모델 학습·평가 | CC BY 4.0 (주석) |
| [ABO](https://amazon-berkeley-objects.s3.amazonaws.com/index.html) | 재식별 헤드 학습 | CC BY 4.0 |

- 가중치는 Git이 아니라 GitHub Release로 공유합니다. 깊이 모델 Release에는 원본 라이선스 파일(Apache-2.0)을 함께 올렸습니다.
- 평가 데이터 원본과 개인 방 영상은 저장소에 올리지 않습니다.
- ARKitScenes 출처: Baruch et al., "ARKitScenes: A Diverse Real-World Dataset for 3D Indoor Scene Understanding Using Mobile RGB-D Data", NeurIPS 2021 Datasets and Benchmarks Track. 원본은 저장소에 올리지 않고, 장면 번호 목록(`experiments/size-estimation/`)과 학습한 보정 모델만 올립니다.
- 외부 API: 행정안전부 주소 검색, 공공데이터포털 건축물대장, 카카오 로컬·길찾기, 채팅형 목록 수정용 LLM API.
- AI 도구: 코드 작성·리뷰·문서화에 Claude Code를 사용했습니다(해당 커밋에 `Co-Authored-By: Claude` 표기).

## 13. 라이선스

이 프로젝트는 [GNU AGPL-3.0](LICENSE)을 따릅니다. 물품 인식에 쓰는 Ultralytics YOLO11이 AGPL-3.0이라 같은 라이선스로 공개합니다.

---

### 이사 준비를 싹, 짐싹!

**방 촬영으로 시작하는 간편한 이사 준비**
