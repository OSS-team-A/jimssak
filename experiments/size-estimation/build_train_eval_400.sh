#!/usr/bin/env bash
# 짐줄자 학습형 보정의 추가 학습 데이터(outputs/train-eval-400)를 만든다.
# ARKitScenes Training 폴드에서 방 400곳(방마다 장면 1개, seed 20261130)을 받아 측정 작업을 만들고
# Depth Anything V2로 깊이 측정까지 돌린다. 검증 세트(최종 평가용 holdout 포함)는 건드리지 않는다.
# 중간에 끊겨도 다시 실행하면 받아 둔 파일은 다시 받지 않는다.
#
#   bash experiments/size-estimation/build_train_eval_400.sh
#
# 필요: outputs/arkit-depth-fix/metadata.csv (ARKitScenes 메타데이터), 깊이 모델 체크포인트
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
source .venv/bin/activate 2>/dev/null || true

OUT=outputs/train-eval-400
LIST=experiments/size-estimation/arkitscenes-train-scans.txt
mkdir -p "$OUT"
SCANS=()
while read -r scan; do [[ -n $scan ]] && SCANS+=(--scan "$scan"); done < "$LIST"

# macOS에서는 측정 중 잠자기를 막는다.
KEEP_AWAKE=()
command -v caffeinate >/dev/null && KEEP_AWAKE=(caffeinate -i)

echo "== 1/2 작업 만들기 ($(wc -l < "$LIST" | tr -d ' ')개 장면)"
${KEEP_AWAKE[@]+"${KEEP_AWAKE[@]}"} python -m ai.training.arkitscenes_jobs experiments/size-estimation/arkitscenes-split.json \
  --metadata outputs/arkit-depth-fix/metadata.csv --cache outputs/arkitscenes-cache \
  --output "$OUT" "${SCANS[@]}" 2>&1 | tee "$OUT/build.log"

echo "== 2/2 깊이 측정"
${KEEP_AWAKE[@]+"${KEEP_AWAKE[@]}"} python -m ai.measurement.moving_video "$OUT/job.json" --model depth-anything-v2 \
  --device auto --output "$OUT/dav2.json" 2>&1 | tee "$OUT/measure.log"
echo "== 끝: $OUT/dav2.json"
