"""YOLOE 보충 탐지 후처리 테스트 (합성 기록, YOLOE 모델 없이)."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jimssak_ai1.builtin import find_builtin_units  # noqa: E402
from jimssak_ai1.common import write_csv  # noqa: E402
from jimssak_ai1.pipeline import ITEM_FIELDS  # noqa: E402
from jimssak_ai1.supplement import build_supplement  # noqa: E402
from jimssak_ai1.video_items import build_item_json  # noqa: E402


def _write(path: Path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def _setup(tmp: Path):
    supp, ours = [], []
    for k in range(10):
        fi = k * 6
        dets = [
            # 1: PC 본체 — 우리 품목에 없음 → 보충
            {
                "name": "computer tower",
                "role": "item",
                "conf": 0.8,
                "track_id": 1,
                "box_xyxy": [100, 100, 200, 400],
            },
            # 2: 책상 — 우리 모델이 같은 자리에 desk로 이미 잡음 → 버림
            {
                "name": "desk",
                "role": "item",
                "conf": 0.7,
                "track_id": 2,
                "box_xyxy": [300, 300, 700, 600],
            },
            # 3: 선반 — 싱크대 단서에 붙어 있음 → 붙박이로 제외
            {
                "name": "shelf",
                "role": "item",
                "conf": 0.6,
                "track_id": 3,
                "box_xyxy": [800, 500, 1000, 900],
            },
            {
                "name": "sink",
                "role": "context",
                "conf": 0.9,
                "track_id": 9,
                "box_xyxy": [1000, 400, 1300, 520],
            },
            # 4: 같은 PC를 shelf라는 단어로도 잡음(확신도 낮음) → 같은 자리라 버림
            {
                "name": "shelf",
                "role": "item",
                "conf": 0.3,
                "track_id": 4,
                "box_xyxy": [102, 98, 201, 402],
            },
        ]
        # 5: 2장만 나온 낮은 확신도 → 버림
        if k < 1:
            dets.append(
                {
                    "name": "desk",
                    "role": "item",
                    "conf": 0.15,
                    "track_id": 5,
                    "box_xyxy": [0, 0, 50, 50],
                }
            )
        supp.append({"frame_idx": fi, "time_sec": fi / 30, "detections": dets})
        ours.append(
            {
                "frame_idx": fi,
                "detections": [
                    {
                        "category": "desk",
                        "conf": 0.5,
                        "box_xyxy": [310, 305, 690, 600],
                        "track_id": 7,
                    },
                    # 우리 모델 오븐(가스레인지): 싱크대 단서 바로 옆 → 붙박이
                    {
                        "category": "oven",
                        "conf": 0.4,
                        "box_xyxy": [1300, 400, 1500, 520],
                        "track_id": 8,
                    },
                ],
            }
        )
    (tmp / "supp").mkdir()
    _write(tmp / "supp" / "supp_frames.jsonl", supp)
    _write(tmp / "frames.jsonl", ours)
    return tmp / "supp", tmp / "frames.jsonl"


def test_supplement_rules(tmp_path):
    sd, ours = _setup(tmp_path)
    res = build_supplement(sd, ours)
    names = sorted(i["class_name"] for i in res["items"])
    assert names == ["pc_tower", "shelf"]
    why = {d["track"]: d["why"] for d in res["dropped"]}
    assert why[2] == "우리 모델이 이미 잡음"
    assert "같은 자리" in why[4]
    assert why[5] == "짧거나 확신도 낮음"
    pc = next(i for i in res["items"] if i["class_name"] == "pc_tower")
    assert pc["status"] == "confirmed" and pc["class_name_ko"] == "컴퓨터 본체"

    bi = find_builtin_units(
        ours, {7: "T00007", 8: "T00008"}, supplement_frames=res["frames"]
    )
    shelf = next(
        i["source_item_id"] for i in res["items"] if i["class_name"] == "shelf"
    )
    assert bi["reasons"][shelf] == ["kitchen_context"]
    assert bi["reasons"]["T00008"] == ["kitchen_context"]  # 싱크대 옆 오븐(가스레인지)
    assert "T00007" not in bi["item_to_unit"]  # 책상은 단서에 안 붙음
    assert (
        bi["item_to_unit"][shelf] == bi["item_to_unit"]["T00008"]
    )  # 같은 싱크대 → 한 묶음


def test_supplement_items_in_export(tmp_path):
    sd, ours = _setup(tmp_path)
    res = build_supplement(sd, ours)
    bi = find_builtin_units(ours, {}, supplement_frames=res["frames"])
    run = tmp_path / "run"
    run.mkdir()
    write_csv(run / "items.csv", [], ITEM_FIELDS)
    (run / "frames.jsonl").write_text("", encoding="utf-8")
    doc = build_item_json(
        run_dir=run,
        items_csv=run / "items.csv",
        video_id="v",
        model_label="m",
        emb_ref=None,
        emb_keys=None,
        out_path=tmp_path / "items.json",
        builtin=bi,
        supplement=res,
    )
    assert doc["n_supplement_items"] == 1
    it = doc["items"][0]
    assert it["class_name"] == "pc_tower" and it["source"] == "yoloe_supplement"
    assert it["review_required"] is True
    assert it["representative_image"].startswith("supplement/items/yoloe_T00001")
    assert [e["class_name"] for e in doc["excluded_builtin"]] == ["shelf"]
