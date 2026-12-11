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


def _frames_jsonl(path, frames):
    """frames: {frame_idx: [(track_id, category, box)]}"""
    with open(path, "w", encoding="utf-8") as f:
        for fi in sorted(frames):
            dets = [
                {"track_id": t, "category": c, "box_xyxy": list(b), "conf": 0.6}
                for t, c, b in frames[fi]
            ]
            f.write(json.dumps({"frame_idx": fi, "detections": dets}) + "\n")


def test_same_moment_screen_labels_merged(tmp_path):
    """한 모니터에 monitor·television이 동시에 붙으면 한 물건, 나란히 놓인 두 모니터는 두 물건."""
    run = tmp_path / "run"
    run.mkdir()
    rows = [
        _row("T00001", "monitor", 0.0, 1.0, 1),  # 왼쪽 모니터
        _row("T00002", "television", 0.0, 1.0, 2),  # 같은 왼쪽 모니터에 붙은 두 번째 이름표
        _row("T00003", "monitor", 0.0, 1.0, 3),  # 오른쪽 모니터(따로 있는 물건)
    ]
    write_csv(run / "items.csv", rows, ITEM_FIELDS)
    np.savez(
        run / "track_features.npz",
        T00001__frames=np.arange(0, 10),
        T00002__frames=np.arange(0, 10),
        T00003__frames=np.arange(0, 10),
    )
    frames = {
        fi: [
            (1, "monitor", (100, 100, 300, 250)),
            (2, "television", (105, 98, 302, 255)),
            (3, "monitor", (320, 100, 520, 250)),
        ]
        for fi in range(10)
    }
    _frames_jsonl(run / "frames.jsonl", frames)
    rng = np.random.default_rng(0)
    E = {}
    for p in ("T00001", "T00002", "T00003"):
        v = rng.normal(size=8)
        E[p] = v / np.linalg.norm(v)
    groups = embedding_relink(run, E, 0.85, tmp_path / "relink", "trained")
    ids = sorted(g["track_ids"] for g in groups)
    assert ids == ["1;2", "3"]
    merged_path = tmp_path / "relink" / "same_object_merges.json"
    merged = json.loads(merged_path.read_text(encoding="utf-8"))
    assert merged["groups"][0]["tracks"] == ["T00001", "T00002"]


def test_same_moment_rule_ignores_other_classes(tmp_path):
    """수납장·상자는 겹쳐도 합치지 않고(문짝 줄·쌓은 상자), 이름이 다른 품목은 상자가 거의 같을 때만
    합친다(의자·소파 IoU 1.0은 합침, 의자·조명 IoU 약 0.7은 따로, 수납장은 이름이 달라도 제외)."""
    from jimssak_ai1.video_items import same_object_groups

    def tr(c, t):
        return {"class": c, "frames": [0, 1], "row": {"track_ids": str(t)}}

    tracks = {"T00001": tr("cabinet", 1), "T00002": tr("cabinet", 2), "T00003": tr("chair", 3),
              "T00004": tr("sofa", 4), "T00005": tr("lamp", 5), "T00006": tr("fan", 6)}
    run = tmp_path / "run"
    run.mkdir()
    box = (0, 0, 100, 100)
    _frames_jsonl(
        run / "frames.jsonl",
        {fi: [(1, "cabinet", box), (2, "cabinet", box), (3, "chair", (500, 0, 600, 100)),
              (4, "sofa", (500, 0, 600, 100)), (5, "lamp", (800, 0, 900, 100)),
              (6, "fan", (800, 0, 900, 70))]
         for fi in range(3)},
    )
    assert [g["tracks"] for g in same_object_groups(run, tracks)] == [["T00003", "T00004"]]


def test_same_moment_clothes_rack_and_cross_name(tmp_path):
    """실제 방 영상 사례: 행거 한 대에 상자 3개(서로 안에 듦) → 하나,
    제습기에 lamp가 같이 붙음 → 하나.
    이름은 더 오래 보인 dehumidifier."""
    run = tmp_path / "run"
    run.mkdir()
    rows = [
        _row("T00001", "cabinet", 0.0, 1.0, 1),
        _row("T00002", "cabinet", 0.0, 1.0, 2),
        _row("T00003", "cabinet", 0.0, 1.0, 3),
        _row("T00004", "cabinet", 0.0, 1.0, 4),
        _row("T00005", "cabinet", 0.0, 0.3, 5),
    ]
    for r, cat, n in zip(rows, ["clothes_rack", "clothes_rack", "clothes_rack", "dehumidifier",
                                "lamp"], [10, 10, 10, 10, 3]):
        r.update(category=cat, category_ko=cat, model_class=cat, n_frames=n)
    rows[4]["max_conf"] = 0.9  # 오답 이름이 더 높은 점수여도 오래 보인 이름을 쓴다
    write_csv(run / "items.csv", rows, ITEM_FIELDS)
    np.savez(run / "track_features.npz",
             **{f"T0000{i}__frames": np.arange(0, 10 if i < 5 else 3) for i in range(1, 6)})
    frames = {}
    for fi in range(10):
        f = [(1, "clothes_rack", (100, 0, 400, 1000)), (2, "clothes_rack", (120, 0, 380, 900)),
             (3, "clothes_rack", (110, 100, 400, 1000)), (4, "dehumidifier", (600, 500, 800, 900))]
        if fi < 3:
            f.append((5, "lamp", (602, 500, 800, 900)))
        frames[fi] = f
    _frames_jsonl(run / "frames.jsonl", frames)
    rng = np.random.default_rng(1)
    E = {}
    for k in range(1, 6):
        v = rng.normal(size=8)
        E[f"T0000{k}"] = v / np.linalg.norm(v)
    groups = embedding_relink(run, E, 0.85, tmp_path / "relink", "trained")
    got = sorted((g["track_ids"], g["category"]) for g in groups)
    assert got == [("1;2;3", "clothes_rack"), ("4;5", "dehumidifier")]


def test_same_moment_bed_mattress_and_chair_parts(tmp_path):
    """침대 안 매트리스는 침대 하나로(이름은 침대), 의자 안 등받이 조각은 의자 하나로.
    나란히 놓인 의자 두 개는 따로 남는다."""
    from jimssak_ai1.video_items import RELINK_CLASS, same_object_groups

    def tr(cat, tid):
        return {"class": RELINK_CLASS.get(cat, cat), "frames": [0, 1, 2],
                "row": {"track_ids": str(tid)}}

    tracks = {"T00001": tr("bed", 1), "T00002": tr("mattress", 2), "T00003": tr("chair", 3),
              "T00004": tr("chair", 4), "T00005": tr("chair", 5)}
    run = tmp_path / "run"
    run.mkdir()
    _frames_jsonl(
        run / "frames.jsonl",
        {fi: [(1, "bed", (0, 300, 600, 700)), (2, "mattress", (20, 300, 580, 500)),
              (3, "chair", (700, 300, 900, 700)), (4, "chair", (720, 300, 820, 450)),
              (5, "chair", (950, 300, 1150, 700))] for fi in range(3)},
    )
    groups = sorted(g["tracks"] for g in same_object_groups(run, tracks))
    assert groups == [["T00001", "T00002"], ["T00003", "T00004"]]


def test_two_cabinets_next_to_kitchen_appliance_are_a_row():
    """하부장 문짝 2개 + 맞닿은 주방 가전(세탁기·오븐) → 붙박이 줄. 가전이 없으면 줄 아님."""
    two = [_d("cabinet", [0, 500, 100, 800]), _d("cabinet", [100, 500, 200, 800])]
    assert frame_rows(two) == []
    rows = frame_rows(two + [_d("oven", [200, 500, 320, 800])])
    assert len(rows) == 1 and sorted(rows[0]) == [0, 1, 2]
