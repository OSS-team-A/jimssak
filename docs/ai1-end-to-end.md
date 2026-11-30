# AI 1 마스크로 잰 크기 오차 (end-to-end)

개발용 평가(`docs/dev-evaluation.md`)는 가구 영역을 3D 정답 상자에서 만든 마스크로 준다.
인식 오차를 빼고 크기 추정만 보기 위해서다. 실제 서비스에서는 AI 1이 만든 마스크가 들어가므로,
같은 ARKitScenes 재생 영상에 AI 1을 돌려 그 마스크로도 재 보았다.

- 코드: `experiments/size-estimation/ai1_end_to_end.py`
- AI 1 코드는 바꾸지 않았다. 서비스와 같이 `infer.py` → `link_reappearance.py` →
  `ai1_adapter.from_run`을 쓴다. 재생 영상은 휴대폰 화면처럼 세로로 세워 넣고, 프레임 간격이
  이미 0.2초라 모든 프레임을 처리한다(`--vid-stride 1`).
- AI 1 물품과 정답 물체는 둘이 함께 보인 프레임의 평균 마스크 IoU가 0.3 이상이면 같은 물체로 본다.
- 정답 마스크(`gt-mask`)와 AI 1 마스크(`ai1`)를 같은 깊이 모델(Depth Anything V2)과 같은
  서비스 보정(`deployed`)으로 잰다. 두 실행이 함께 잰 치수만 평균한다.

## 실행 (맥)

```bash
gh release download ai1-weights-standard-20261125 -R OSS-team-A/jimssak -p "B1_yolo11s-seg_best.pt" -D weights
PYTHONPATH=. .venv/bin/python experiments/size-estimation/ai1_end_to_end.py outputs/dev-eval-200 \
    --weights weights/B1_yolo11s-seg_best.pt --device cpu --limit 40 --output outputs/ai1-e2e-40
```

`infer.py`는 `mps`를 받지 않으므로 `--device cpu`를 쓴다(저해상도라 충분히 빠르다).
결과는 `report.json`에 저장된다. 영상마다 정답 라벨, AI 1 라벨, 가장 가까웠던 후보와 IoU가 남는다.

## 결과 (개발용 재생 영상 40개, 2026-11-30)

### 인식: 정답 물체 37개 중 17개를 찾음 (46%)

| 종류 | 찾음 / 전체 |
|---|---:|
| 스툴 | 4 / 5 |
| 소파 | 1 / 1 |
| 수납장 | 9 / 17 |
| 테이블 | 2 / 8 |
| 의자 | 1 / 6 |

- 찾은 물체의 마스크 IoU 평균은 0.61이다.
- 놓친 20개 중 17개는 가장 가까운 후보의 IoU가 0.15 이하(다른 종류)였고, 3개 영상은 AI 1이
  등록한 물품이 없었다. 경계에 걸린 경우가 아니라 실제로 못 찾은 것이다.
- 정답에 없는 물품이 159개 더 잡혔다. ARKitScenes 정답은 장면당 1~2개 물체만 쓰므로 오인식
  수로 읽으면 안 된다.

### 크기: AI 1이 찾은 물체 16개(치수 48개)

| 조건 | 보정 | 정답 마스크 | AI 1 마스크 |
|---|---|---:|---:|
| 일반 영상 | 보정 전 | 25.84cm | 22.05cm |
| 일반 영상 (서비스 조건) | 보정 후 | 8.78cm | **9.50cm** |
| ARKit 촬영 | 보정 전 | 13.53cm | 18.59cm |
| ARKit 촬영 | 보정 후 | 7.71cm | 9.67cm |

- 서비스 조건(일반 영상, 보정 후)에서 AI 1 마스크로 바꿔도 평균 오차가 0.7cm 늘었다.
  가로가 가장 많이 늘었다(9.4 → 13.7cm).
- 보정 전에는 일반 영상에서 AI 1 마스크가 더 좋다. 지금 보정은 정답 마스크로 학습했으므로,
  AI 1 마스크로 다시 학습하면 차이를 더 줄일 여지가 있다.

## 읽을 때 주의할 점

- 재생 영상은 ARKitScenes `lowres_wide`(256×192)라 실제 휴대폰 영상보다 화질이 훨씬 낮다.
  인식률 46%는 실제보다 나쁘게 나온 값으로 본다.
- 보정 후 숫자는 이 개발용 장면으로 보정을 학습했으므로 두 실행 모두 낙관적이다.
  절대값보다 두 실행의 차이를 본다. (방 단위 교차검증 기준 서비스 오차는 10.78cm,
  `docs/size-calibration.md`)
- 168개 재생 영상 중 앞의 40개만 돌렸다.

결론: AI 1이 찾은 가구는 정답 마스크와 거의 같은 정확도로 잰다. 남은 과제는 크기보다 인식,
특히 의자와 테이블이다.
