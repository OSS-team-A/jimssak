# 크기 보정 (일반 영상의 과대 추정 줄이기)

`ai.measurement.calibration`은 개발용 장면 측정 결과로 크기 보정 배율을 학습하고,
측정 결과에 적용한다. 모델 가중치 없이 실행된다.

## 왜 필요한가

개발용 ARKitScenes 장면 100개(가구 71개, 치수 213개)를 Depth Anything V2로 측정한 결과,
일반 영상(카메라 위치 없음, 웹 서비스와 같은 조건)은 크기를 일정하게 크게 냈다.

| 치수 | 추정/실제 중앙값 |
|---|---:|
| 가로 | 1.54 |
| 깊이 | 1.51 |
| 높이 | 1.19 |
| 전체 | 1.39 |

장면마다 차이는 있지만(10~90백분위 1.10~1.70) 거의 항상 크다. ARKit 영상은 여러 시점
결합이 되면 1.01로 치우침이 없고, 프레임별 중앙값으로 잰 경우만 1.50으로 크다.

## 방법

(영상 종류, 치수, 측정 방식)마다 `log(실제/추정)`의 중앙값으로 배율을 정한다. 표본이
10개 미만인 묶음은 (영상 종류, 치수), 그다음 영상 종류 전체의 배율을 쓴다. 길이를 아는
물건으로 이미 맞춘 영상(`reference_scaled`)은 건드리지 않는다. 보정한 물품에는
`size_calibrated` 표시가 붙는다.

`fit`은 방(ARKitScenes `visit_id`) 하나씩 빼고 나머지로 학습해 빠진 방을 채점한 결과도
함께 낸다. 같은 방의 다른 영상이 학습과 채점에 섞이지 않는다.

## 결과

개발용 장면 100개에서 Depth Anything V2 측정값으로 학습했다(방 42개, 영상 142개, 치수 426개).
방 하나씩 빼고 학습해 빠진 방을 채점한 평균 절대오차(cm)와 상대오차 10% 이내 비율이다.

| 영상 | 보정 | 가로 | 깊이 | 높이 | 전체 | 10% 이내 |
|---|---|---:|---:|---:|---:|---:|
| 일반 영상 | 없음 | 34.0 | 23.4 | 18.4 | 25.3 | 12% |
| 일반 영상 | **보정** | **16.2** | **10.1** | **11.0** | **12.5** | **35%** |
| ARKit | 없음 | 18.8 | 12.6 | 13.4 | 14.9 | 34% |
| ARKit | **보정** | **13.0** | **8.9** | **8.7** | **10.2** | **41%** |

일반 영상 오차가 절반(25.3 → 12.5cm)으로 줄었다. 배율은
[depth-anything-v2.json](../ai/measurement/calibration/depth-anything-v2.json)에 있다.
일반 영상 여러 시점 결합 기준 가로 0.72, 깊이 0.66, 높이 0.91배다.

### 장면 200개로 다시 학습 (2026-11-27)

지금 배율 파일은 개발용 장면 200개(방 75개, 가구 168개, 치수 504개씩)로 다시 학습한 것이다.

| 영상 | 보정 | 가로 | 깊이 | 높이 | 전체 | 10% 이내 |
|---|---|---:|---:|---:|---:|---:|
| 일반 영상 | 없음 | 39.9 | 22.3 | 21.6 | 27.9 | 12% |
| 일반 영상 | **보정** | **17.4** | **9.7** | **13.8** | **13.6** | **30%** |
| ARKit | 없음 | 17.8 | 12.7 | 15.8 | 15.4 | 36% |
| ARKit | **보정** | **11.3** | **8.3** | **10.6** | **10.0** | **45%** |

100개 때(12.5cm)보다 조금 큰 13.6cm가 나왔다. 가구가 두 배로 늘면서 숫자가 실제에 가까워진 것으로 본다.
배율은 거의 그대로다(일반 영상 여러 시점 결합: 가로 0.65, 깊이 0.70, 높이 0.91배).

## 맥에서 실행

학습 (몇 초):

```bash
python -m ai.measurement.calibration fit outputs/dev-eval-200/truth.json outputs/dev-eval-200/dav2.json --metadata outputs/arkit-depth-fix/metadata.csv --output ai/measurement/calibration/depth-anything-v2.json
```

출력의 `leave_one_room_out`에서 `raw`(보정 전)와 `calibrated`(보정 후)를 비교한다.
`within10`은 상대오차 10% 이내 비율이다.

측정 결과에 적용:

```bash
python -m ai.measurement.calibration apply outputs/result.json --calibration ai/measurement/calibration/depth-anything-v2.json --output outputs/result-calibrated.json
```

배율은 깊이 모델마다 다르므로 모델별로 따로 학습한다. 최종 평가용 장면은 학습과 배율
선택에 쓰지 않는다.

## 학습형 보정 (일반 영상)

축별 배율은 같은 축의 모든 측정값에 같은 숫자를 곱한다. 그런데 일반 영상의 오차는 축뿐 아니라
가구 종류, 다른 두 치수, 측정 방식, 관측 수에 따라서도 달라진다. 그래서 이 특징들로
`log(정답 / 측정값)`을 예측하는 작은 트리 모델(그래디언트 부스팅, 트리 300개, 깊이 3)을 학습했다.

- 코드: `ai/measurement/learned_correction.py`, 모델: `ai/measurement/calibration/learned-depth-anything-v2.json`
- 학습은 scikit-learn(`pip install -e '.[train]'`)으로 하고, 트리를 JSON으로 내보낸다.
  서비스는 numpy로만 계산한다. 내보낸 트리의 예측은 scikit-learn 예측과 같다(최대 차이 0).
- 일반 영상(`rgb_metric_depth_pnp`)에만 적용한다. ARKit 캡처는 기존 축별 배율을 그대로 쓴다.
- 크기 분포(`size_prior`)는 이 보정의 오차 모델로 당긴다. 오차 모델은 방을 5묶음으로 나눠, 학습에 안 쓴 방에 대한 예측의 잔차로 구했다.

### 학습 데이터
- 개발용 장면 200개(`outputs/dev-eval-200`, ARKitScenes Validation): 치수 504개
- ARKitScenes **Training** 폴드에서 방 400곳을 골라 새로 만든 측정(`outputs/train-eval-400`): 방 183곳, 가구 284개, 치수 852개
- 합계: 방 258곳, 치수 1,356개. 최종 평가용 holdout은 쓰지 않았다.

### 결과 (개발용 장면 200개, 일반 영상, 방 하나씩 빼는 교차검증, 크기 분포까지)
배포와 같은 절차로 쟀다. 빼 둔 방은 트리, 오차 모델, 크기 분포 학습에 모두 쓰지 않았다.

| 방식 | 평균 오차 | 5cm 이내 | 10cm 이내 |
|---|---:|---:|---:|
| 축별 배율 (이전, 개발 200으로 학습) | 11.28cm | 35% | 61% |
| 축별 배율 (개발 + 학습 400) | 11.15cm | 35% | 61% |
| **학습형 보정 (개발 + 학습 400)** | **10.78cm** | 35% | 63% |

데이터를 1.7배 늘려도 개선은 0.1~0.4cm였다. 남은 오차는 보정이 아니라 깊이 모델과 가구 영역에서 생긴다.

재현:
```bash
pip install -e '.[train]'
python -m ai.measurement.learned_correction fit \
    --set outputs/dev-eval-200 --set outputs/train-eval-400 \
    --metadata outputs/arkit-depth-fix/metadata.csv \
    --evaluate outputs/dev-eval-200 \
    --size-prior ai/measurement/calibration/size-prior-depth-anything-v2.json \
    --objects outputs/arkitscenes-dev-objects.csv \
    --output ai/measurement/calibration/learned-depth-anything-v2.json
```
Training 폴드 데이터는 [`experiments/size-estimation/build_train_eval_400.sh`](../experiments/size-estimation/build_train_eval_400.sh)로 만든다(장면 목록 `experiments/size-estimation/arkitscenes-train-scans.txt`, 방마다 장면 하나, seed 20261130).

### 처음부터 다시 학습하기

`outputs/`는 git에 올라가지 않으므로, 새로 받은 저장소에서는 아래 순서로 학습 데이터를 직접 만든다.
1~4번은 Apple 서버에서 [ARKitScenes](https://github.com/apple/ARKitScenes)를 내려받는다(인터넷 필요, 받는 파일 약 5GB).
내려받아 쓰는 것은 ARKitScenes [라이선스](https://github.com/apple/ARKitScenes/blob/main/LICENSE)에 동의하는 것이다.
4번과 5번은 장면 600개를 깊이 모델로 재므로 오래 걸린다. GPU나 Apple Silicon 맥을 권장한다.

```bash
# 0. 패키지와 깊이 모델 (체크포인트 받는 법은 README "실행 방법"의 GitHub Release 안내)
pip install -e '.[vision,depth,train]'

# 1. ARKitScenes 영상 목록(metadata.csv). 경로는 기존 명령들과 맞춘 것이다.
mkdir -p outputs/arkit-depth-fix
curl -L -o outputs/arkit-depth-fix/metadata.csv \
    https://docs-assets.developer.apple.com/ml-research/datasets/arkitscenes/v1/raw/metadata.csv

# 2. 개발용 가구 목록과 정답 치수 (크기 분포와 채점에 쓴다)
python -m ai.training.arkitscenes_split objects \
    experiments/size-estimation/arkitscenes-split.json --side development \
    --metadata outputs/arkit-depth-fix/metadata.csv \
    --annotations outputs/arkitscenes-annotations --download \
    --output outputs/arkitscenes-dev-objects.csv

# 3. 개발용 장면 200개 (기본 seed 20261125로 고르면 학습에 쓴 200개와 같은 장면이 나온다)
python -m ai.training.arkitscenes_jobs experiments/size-estimation/arkitscenes-split.json \
    --metadata outputs/arkit-depth-fix/metadata.csv --scenes 200 \
    --cache outputs/arkitscenes-cache --output outputs/dev-eval-200
python -m ai.measurement.moving_video outputs/dev-eval-200/job.json \
    --model depth-anything-v2 --device auto --output outputs/dev-eval-200/dav2.json

# 4. Training 폴드 방 400곳
bash experiments/size-estimation/build_train_eval_400.sh

# 5. 학습 (위 "재현" 명령과 같다)
python -m ai.measurement.learned_correction fit \
    --set outputs/dev-eval-200 --set outputs/train-eval-400 \
    --metadata outputs/arkit-depth-fix/metadata.csv \
    --evaluate outputs/dev-eval-200 \
    --size-prior ai/measurement/calibration/size-prior-depth-anything-v2.json \
    --objects outputs/arkitscenes-dev-objects.csv \
    --output ai/measurement/calibration/learned-depth-anything-v2.json
```

최종 평가용 장면(holdout)은 3번과 4번 어디에도 들어가지 않는다. `arkitscenes_jobs`가 섞이면 멈춘다.

### 학습 곡선 (트리 수에 따른 평균 오차)

같은 특징과 설정(`PARAMS`)으로 방을 5묶음으로 나눠 학습하고, 트리를 하나씩 더할 때마다 평균 절대오차를 쟀다.
치수 1,356개, 방 258곳. 크기 분포는 적용하지 않은 값이라 최종 10.78cm보다 조금 크다.

| 트리 수 | 1 | 10 | 50 | 100 | 150 | 200 | 300 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 학습에 쓴 방 | 14.09 | 12.86 | 10.96 | 10.17 | 9.75 | 9.47 | 8.99 |
| **처음 보는 방** | 14.14 | 13.02 | 11.60 | 11.30 | **11.22** | 11.24 | 11.31 |

보정 전 오차는 27.13cm다. 처음 보는 방의 오차는 트리 167개에서 가장 작고(11.21cm), 그 뒤로는 학습에 쓴 방만 더 맞춰진다.
트리 300개는 처음 정한 설정값이며 이 곡선을 보고 고른 값은 아니다. 150개 정도로 줄여도 성능은 같다.

```bash
PYTHONPATH=. python experiments/size-estimation/learning_curve.py \
    --set outputs/dev-eval-200 --set outputs/train-eval-400 \
    --metadata outputs/arkit-depth-fix/metadata.csv \
    --output experiments/size-estimation/results/learning-curve.json
```
결과: [`experiments/size-estimation/results/learning-curve.json`](../experiments/size-estimation/results/learning-curve.json)

### 품목별·축별 오차 (개발용 장면 200개, 배포 절차 그대로)

위 결과표와 같은 방식(방 하나씩 빼고 트리·오차 모델·크기 분포를 모두 다시 학습)으로 잰 치수 504개를 품목과 축으로 나눴다.

| 구분 | 치수 수 | 보정 전 | 평균 오차 | 중앙값 | 10cm 이내 |
|---|---:|---:|---:|---:|---:|
| 전체 | 504 | 27.9 | **10.8** | 7.0 | 62% |
| 가로 | 168 | 39.9 | 14.4 | 9.3 | 53% |
| 앞뒤 | 168 | 22.3 | 6.6 | 5.0 | 75% |
| 높이 | 168 | 21.6 | 11.4 | 7.7 | 57% |
| 수납장(cabinet) | 207 | 29.0 | 12.7 | 7.6 | 57% |
| 테이블(table) | 108 | 25.4 | 11.2 | 8.4 | 56% |
| 의자(chair) | 102 | 31.4 | 6.8 | 5.8 | 75% |
| 스툴(stool) | 57 | 21.9 | 6.8 | 5.2 | 79% |
| 선반(shelf) | 15 | 36.9 | 12.4 | 10.8 | 47% |

가로 오차가 가장 크고, 의자·스툴처럼 작은 가구가 정확하다. 소파(9개), 침대(3개), 세탁기(3개)는 표본이 너무 적어 표에서 뺐다(결과 파일에는 있다).

```bash
PYTHONPATH=. python experiments/size-estimation/per_label_errors.py \
    --set outputs/dev-eval-200 --set outputs/train-eval-400 \
    --metadata outputs/arkit-depth-fix/metadata.csv \
    --objects outputs/arkitscenes-dev-objects.csv --evaluate dev-eval-200 \
    --output experiments/size-estimation/results/per-label-errors.json
```
결과: [`experiments/size-estimation/results/per-label-errors.json`](../experiments/size-estimation/results/per-label-errors.json)
