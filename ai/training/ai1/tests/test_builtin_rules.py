"""붙박이 묶음 규칙, 재등장 연결 임계값 하한, TV·모니터 통일 테스트 (합성 데이터)."""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jimssak_ai1.builtin import find_builtin_units, frame_rows  # noqa: E402
from jimssak_ai1.common import write_csv  # noqa: E402
from jimssak_ai1.pipeline import ITEM_FIELDS  # noqa: E402
from jimssak_ai1.video_items import (  # noqa: E402
    build_item_json,
    effective_relink_threshold,
    embedding_relink,
)


def _d(label, box, g=None):
    return {"label": label, "box": box, "g": g, "conf": 0.5}


def test_two_rows_found_even_when_x_order_interleaves():
    # 위 줄(상부장)과 아래 줄(하부장)의 x 위치가 엇갈린다 → 예전 x 정렬 체인은 줄이 섞여 끊겼다
    up = [_d("cabinet", [x, 0, x + 180, 470]) for x in (0, 178, 356)]
    low = [_d("cabinet", [x, 750, x + 170, 1100]) for x in (90, 258, 426)]
    dets = [up[0], low[0], up[1], low[1], up[2], low[2]]
    rows = frame_rows(dets)
    assert sorted(sorted(r) for r in rows) == [[0, 2, 4], [1, 3, 5]]


def test_not_a_row():
    two = [_d("cabinet", [0, 0, 100, 300]), _d("cabinet", [100, 0, 200, 300])]
    assert frame_rows(two + [_d("chair", [200, 0, 300, 300])]) == []  # 같은 종류 2개뿐
    spaced = [_d("cabinet", [x, 0, x + 100, 300]) for x in (0, 300, 600)]
    assert frame_rows(spaced) == []  # 서로 떨어져 있음
    mixed = [_d("cabinet", [0, 0, 100, 300]), _d("wardrobe", [100, 0, 200, 300])]
    mixed.append(_d("bookshelf", [200, 0, 300, 300]))
    assert (
        frame_rows(mixed) == []
    )  # 서로 다른 수납 가구를 벽에 나란히 둔 방은 붙박이가 아님


def test_attach_kitchen_appliance():
    row = [_d("cabinet", [x, 500, x + 100, 800]) for x in (0, 100, 200)]
    oven = _d("oven", [300, 500, 400, 800])
    far_oven = _d("oven", [900, 0, 1000, 200])
    rows = frame_rows(row + [oven, far_oven])
    assert len(rows) == 1 and 3 in rows[0] and 4 not in rows[0]


def _frames(tmp: Path, n=20):
    lines = []
    for fi in range(n):
        dets = []
        for k, x in enumerate((0, 101, 202)):  # 트랙 1~3: 늘 붙어 있는 주방장 문짝
            dets.append(
                {
                    "track_id": k + 1,
                    "category": "cabinet",
                    "conf": 0.6,
                    "box_xyxy": [x, 0, x + 100, 300],
                }
            )
        # 트랙 9: 따로 선 수납장. 3프레임만 줄 옆을 스쳐 지나감(전체 20프레임 중 15%)
        x9 = 303 if fi < 3 else 900
        dets.append(
            {
                "track_id": 9,
                "category": "cabinet",
                "conf": 0.6,
                "box_xyxy": [x9, 0, x9 + 100, 300],
            }
        )
        lines.append(json.dumps({"frame_idx": fi, "detections": dets}))
    p = tmp / "frames.jsonl"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def test_units_and_fraction(tmp_path):
    p = _frames(tmp_path)
    res = find_builtin_units(p, {1: "T00001", 2: "T00002", 3: "G00001", 9: "T00009"})
    # 문짝 3개 → 한 묶음. 3프레임만 스친 따로 선 수납장(T00009)은 비율 하한(30%)에 걸려 제외
    assert res["item_to_unit"] == {"T00001": "B001", "T00002": "B001", "G00001": "B001"}
    assert len(res["units"]) == 1 and len(res["units"][0]["items"]) == 3


def test_threshold_floor():
    assert effective_relink_threshold(0.3) == 0.85
    assert effective_relink_threshold(0.9) == 0.9
    assert effective_relink_threshold(None) == 0.85
    assert effective_relink_threshold(0.3, 0.5) == 0.5


def _row(pid, cat, t0, t1, tid, status="confirmed"):
    return {
        "video_id": "v",
        "run_id": "r",
        "pred_item_id": pid,
        "status": status,
        "category": cat,
        "category_ko": {"television": "TV", "monitor": "모니터", "cabinet": "수납장"}[
            cat
        ],
        "model_class": cat,
        "box_fit": "unknown",
        "n_frames": 10,
        "mean_conf": 0.6,
        "max_conf": 0.7,
        "first_frame": int(t0 * 10),
        "last_frame": int(t1 * 10),
        "first_time_sec": t0,
        "last_time_sec": t1,
        "rep_frame_idx": int(t0 * 10),
        "rep_images": f"items/{pid}/rep1.jpg",
        "track_ids": str(tid),
        "track_n_frames": 10,
        "note": "",
    }


def test_screen_relink_and_builtin_exclusion(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    rows = [
        _row("T00001", "television", 0.0, 1.0, 1),
        _row("T00002", "monitor", 2.0, 3.0, 2),  # 시간 안 겹침, 같은 화면
        _row("T00003", "cabinet", 0.0, 3.0, 3),
    ]
    write_csv(run / "items.csv", rows, ITEM_FIELDS)
    np.savez(
        run / "track_features.npz",
        T00001__frames=np.arange(0, 10),
        T00002__frames=np.arange(20, 30),
        T00003__frames=np.arange(0, 30),
    )
    (run / "frames.jsonl").write_text("", encoding="utf-8")
    z = np.ones(4) / 2.0
    E = {"T00001": z, "T00002": z, "T00003": z}
    groups = embedding_relink(run, E, 0.85, tmp_path / "relink", "trained")
    screen = [g for g in groups if g["track_ids"] in ("1;2", "2;1")]
    assert len(screen) == 1  # TV와 모니터를 같은 화면으로 보고 연결
    builtin = {
        "item_to_unit": {"T00003": "B001"},
        "units": [{"unit_id": "B001", "items": ["T00003"]}],
    }
    doc = build_item_json(
        run_dir=run,
        items_csv=tmp_path / "relink" / "items.csv",
        video_id="v",
        model_label="m",
        emb_ref=None,
        emb_keys=None,
        out_path=tmp_path / "items.json",
        builtin=builtin,
    )
    assert doc["n_items"] == 1 and doc["n_excluded_builtin"] == 1
    assert doc["excluded_builtin"][0]["source_item_id"] == "T00003"
    assert doc["items"][0]["class_name_ko"] == "TV·모니터"
    assert doc["items"][0]["display_category"] == "screen"
    assert doc["builtin_units"][0]["unit_id"] == "B001"
