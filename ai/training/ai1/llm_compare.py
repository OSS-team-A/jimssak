#!/usr/bin/env python
"""상용 LLM API(Claude) vs 우리 모델 비교를 '내 PC'에서 실행 (API 키를 GPU 서버에 넘기지 않기 위함).

서버 결과 압축을 푼 폴더의 eval/llm_compare/compare_set.json 에는 비교용 공개 사진 목록(COCO
val2017 주소),
정답, 우리 모델 예측·지연시간이 들어 있다. 이 스크립트는
  1) 같은 사진을 COCO 공식 주소에서 받고
  2) 설정된 LLM 모델에 사진을 보내 품목별 개수를 받고 (응답은 llm_raw_<모델>.jsonl, 이어하기 가능)
  3) 같은 채점 규칙으로 비교표(llm_comparison.csv/json)를 다시 만든다.

API 호출은 과금된다. --yes 없이 실행하면 호출 횟수만 보여주고 끝난다.
개인 방 영상·프레임은 이 스크립트로 보내지 않는다(공개 COCO 사진만 사용).

예)
  set ANTHROPIC_API_KEY=...   (PowerShell: $env:ANTHROPIC_API_KEY="...")
  python llm_compare.py --compare-dir results_from_server/<run>/eval/llm_compare --max-images 20
  --yes
"""

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from jimssak_ai1.common import load_yaml, log, write_csv, write_json  # noqa: E402
from jimssak_ai1.datasources.download import download_file  # noqa: E402
from jimssak_ai1.llm_compare import comparison_table, run_llm_models  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--compare-dir", required=True, help="서버 결과의 eval/llm_compare 폴더")
    ap.add_argument(
        "--profile",
        default=None,
        help="LLM 설정을 가져올 프로필 yaml (기본: compare_set.json 안 설정)",
    )
    ap.add_argument("--max-images", type=int, default=None, help="앞에서부터 N장만 (비용 절약)")
    ap.add_argument(
        "--models", default=None, help="쉼표로 구분한 모델 id만 실행 (예: claude-haiku-5-5)"
    )
    ap.add_argument("--yes", action="store_true", help="과금되는 API 호출에 동의")
    a = ap.parse_args(argv)

    od = Path(a.compare_dir)
    cs = json.loads((od / "compare_set.json").read_text(encoding="utf-8"))
    cfg = (load_yaml(Path(a.profile)).get("llm_compare") if a.profile else None) or cs["llm_config"]
    if a.models:
        keep = set(a.models.split(","))
        cfg = {**cfg, "models": [m for m in cfg["models"] if m["id"] in keep]}
    imgs = [x["name"] for x in cs["images"]][: a.max_images]
    calls = len(imgs) * len(cfg["models"])
    print(
        f"사진 {len(imgs)}장 × 모델 {[m['id'] for m in cfg['models']]} = API 호출 최대 "
        f"{calls}회 (이미 받은 응답은 건너뜀)"
    )
    for m in cfg["models"]:
        print(
            f"  {m['id']}: effort {m.get('effort')}, 단가 {m['price_per_mtok']} $/1M 토큰 "
            f"({cfg.get('price_source', '')})"
        )
    if not a.yes:
        print("--yes 를 붙이면 실제로 호출합니다 (과금).")
        return 0
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ANTHROPIC_API_KEY 환경변수가 없습니다.")
        return 2
    img_dir = ROOT / "data" / "cache" / "llm_compare_imgs"
    for x in cs["images"][: len(imgs)]:
        download_file(x["coco_url"], img_dir / x["name"], quiet=True)
    llm = run_llm_models(cfg, img_dir, imgs, cs["classes"], od)
    gt = {k: v for k, v in cs["ground_truth"].items() if k in set(imgs)}
    ours = {k: v for k, v in cs["ours"]["pred"].items() if k in set(imgs)}
    rows = comparison_table(
        gt,
        ours,
        cs["ours"]["latency_sec"],
        llm,
        cs["classes"],
        f"ours {cs['ours']['label']}",
        f"자체 GPU({cs['ours']['device']}) — 호출 과금 없음",
    )
    write_csv(od / "llm_comparison.csv", rows, list(rows[0].keys()))
    write_json(
        od / "llm_comparison.json",
        {"status": "측정(로컬 실행)", "n_images": len(imgs), "rows": rows},
    )
    log(f"비교표: {od / 'llm_comparison.csv'}")
    for r in rows:
        print(
            f"  {r['method']}: 있음/없음 F1 {r['presence_f1']}, 개수 MAE {r['count_MAE']}, "
            f"지연 {r['latency_sec_mean']}s, 비용/장 {r['cost_usd_per_image']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
