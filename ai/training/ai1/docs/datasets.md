# 짐스캐너(AI 1) 데이터셋

짐스캐너 학습·평가에 쓴 데이터의 출처, 라이선스, 장수와 다시 만드는 방법입니다.
사진 원본은 각 데이터셋의 라이선스(사진마다 다른 Flickr 조건 등) 때문에 다시 배포하지 않고,
**어떤 사진을 썼는지(사진 ID 목록)와 우리가 만든 라벨**을 공개합니다.

## 공개 자료

| 자료 | 위치 | 내용 |
|---|---|---|
| 학습 가중치 | Release [`ai1-weights-max4`](https://github.com/OSS-team-A/jimssak/releases/tag/ai1-weights-max4) | 인식(m·s), 재식별, 목재 손상, 균열 모델 |
| 데이터 목록·라벨 | Release [`ai1-open-data`](https://github.com/OSS-team-A/jimssak/releases/tag/ai1-open-data) `jimssak_ai1_dataset_manifest.tar.gz` | 사진 목록 197,833줄(`images.csv`), YOLO 라벨 145,450개, 폴더별 설정·통계 |
| 손상 비교 세트 | 같은 Release `jimssak_ai1_damage_compare.zip` | 공개 사진 170장(손상 70 + 정상 가구 100), 정답, 짐스캐너 판정 |
| 출처·통계 기록 | [`dataset_meta/`](dataset_meta/) | 라이선스 표, 품목별 확보 현황, 분할 누수 검사, 데이터 통계 |

```bash
gh release download ai1-open-data -R OSS-team-A/jimssak -D open-data
cd open-data && sha256sum -c SHA256SUMS.txt
```

## 출처와 라이선스

| 데이터셋 | 쓰임 | 라이선스 |
|---|---|---|
| LVIS v1 (사진은 COCO 2017) | 물품 세그멘테이션 학습·시험 | 주석 CC BY 4.0, 사진은 사진별 Flickr 라이선스(일부 비상업·변경 금지) |
| Open Images V7 | 약한 7품목 윤곽 보충(학습), 재현율 시험 | 주석 CC BY 4.0, 사진 CC BY 2.0 표기(사진별 보증 없음, 작가·링크는 목록의 manifest csv) |
| HomeObjects-3K (Ultralytics) | 실내 박스 시험 | AGPL-3.0 |
| Amazon Berkeley Objects (ABO) | 재식별 학습·시험, 정상 가구 사진 | CC BY 4.0 |
| 도장 목재 표면 결함 (Zenodo 15679291) | 목재 손상 학습·시험 | CC BY 4.0 |
| VSB 원목 판재 결함 (Kodytek et al. 2022) | 목재 손상 학습·시험 | CC BY 4.0 |
| crack-seg (Ultralytics) | 균열 세그멘테이션 | Public Domain Mark 1.0 |

자세한 확인 근거: [`dataset_meta/licenses.csv`](dataset_meta/licenses.csv), [`../configs/datasets.yaml`](../configs/datasets.yaml)

## 폴더별 장수 (`images.csv` 기준)

| 폴더 | 용도 | 학습 | 검증 | 시험 |
|---|---|---:|---:|---:|
| `lvis_seg` | LVIS 기본 세트(24종) | 29,772 | 3,000 | 1,565 |
| `lvis_seg_occ` | 위 + 천 가림 합성·드문 품목 반복 사본 | 39,248 | 3,000 | 1,565 |
| `lvis_seg_x4` | **max4 인식 모델 학습 세트** = `lvis_seg_occ` 학습 + Open Images 6,113 | 45,361 | | |
| `lvis_test_occ` / `lvis_test_occ_real` | 가림 시험(합성 천 / 실제 물체를 오려 붙임) | | | 1,565 / 1,565 |
| `oi_test` | Open Images 재현율 시험 | | | 273 |
| `homeobjects` | 실내 박스 시험 | 2,057 | 228 | 404 |
| `abo` | 재식별(상품별 폴더) | 52,383(전체) | | |
| `wood_damage` | 목재 손상(도장 목재 + 원목) | 3,673 | 766 | 62 + 733 |
| `wood_damage_abo` | 위 + ABO 정상 가구(오경보 줄이기) | 4,473 | 916 | 62 + 733 + 400 |
| `crackseg` | 균열 | 3,717 | 200 | 112 |

- 같은 사진이 여러 폴더에 들어 있습니다(예: `lvis_seg_x4`는 `lvis_seg_occ` 학습 사진을 그대로 씀).
- `images.csv`의 `variant`가 `occ`면 천 가림 합성, `rfs1`·`rfs2`면 드문 품목 반복 사본입니다. 원본 사진은 `source_id`로 찾습니다.
- 학습·시험 사진이 겹치지 않는지 검사한 결과: [`dataset_meta/split_report.json`](dataset_meta/split_report.json)

## 다시 만들기

사진은 학습 파이프라인이 공식 주소에서 직접 내려받아 같은 규칙으로 다시 만듭니다.
서버 실행 방법은 [`../HANDOFF.md`](../HANDOFF.md), 프로필별 차이는 같은 문서의 "프로필별 내용"을 보세요.

```bash
# [서버 환경 창] max4 학습 세트를 만들고 학습·평가까지 실행
cd /workspace/jimssak && bash scripts/run_all.sh --profile max4
```

이미 만든 데이터 폴더에서 목록·라벨만 다시 뽑을 때(사진은 넣지 않음, `own_`으로 시작하는 직접 라벨은 제외):

```bash
python -u data_tools/export_dataset_manifest.py \
    --dataset-dir data/datasets/<전처리 폴더> --out outputs/dataset_manifest
```

## 손상 비교 세트

`jimssak_ai1_damage_compare.zip` 안의 `README.md`에 사진별 출처와 라이선스가 있습니다.
정답(`truth.json`)은 원본 데이터셋 라벨에서 가져왔고, 정상 가구 사진은 "손상 없음"으로 가정했습니다(사람이 한 장씩 확인하지 않음).
`pred_ours.json`은 짐스캐너 목재 손상 모델의 판정(모델 출력)입니다.
