"""AI1→AI2 변환 규칙 테스트: 4K 축소, 회전 0, 그룹 ID, mask_rle, complete, 붙박이장 의심."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jimssak_ai1.ai2_adapter import build_measurement_input, rle_row_major  # noqa: E402
from jimssak_ai1.common import write_csv  # noqa: E402

TEAM_REPO = Path(__file__).resolve().parents[2] / "jimssak_repo"  # 개발 PC: 팀 레포 클론 위치

F = ["pred_item_id", "status", "category", "track_ids", "mean_conf", "first_frame", "last_frame"]


def _rect(x1, y1, x2, y2):
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


def _make_run(tmp: Path):
    W, H = 3840, 2160  # 4K (회전 적용 후)
    (tmp / "run").mkdir()
    run = tmp / "run"
    (run / "run_manifest.json").write_text(
        json.dumps(
            {"video": {"decoded_width": W, "decoded_height": H, "path": "v.mp4", "sha256": "x"}}
        ),
        encoding="utf-8",
    )
    frames = []
    for fi in range(4):
        dets = []
        # 붙박이장처럼 벽을 따라 붙은 수납장 3개 (트랙 1,2,3)
        for k, x in enumerate((1000, 1410, 1820)):
            dets.append(
                {
                    "category": "cabinet",
                    "conf": 0.6,
                    "box_xyxy": [x, 300, x + 400, 1500],
                    "track_id": k + 1,
                    "mask_polygons": [_rect(x, 300, x + 400, 1500)],
                }
            )
        # 테이블에 가려 두 조각으로 갈라진 소파 (트랙 10 → 프레임 2부터는 트랙 11로 끊김, 재등장
        # 연결로 G00001)
        tid = 10 if fi < 2 else 11
        dets.append(
            {
                "category": "sofa",
                "conf": 0.8,
                "box_xyxy": [100, 1600, 1500, 2000],
                "track_id": tid,
                "mask_polygons": [_rect(100, 1600, 600, 2000), _rect(900, 1600, 1500, 2000)],
            }
        )
        # 화면 가장자리에 걸린 의자 (트랙 20)
        dets.append(
            {
                "category": "chair",
                "conf": 0.7,
                "box_xyxy": [3500, 100, 3840, 600],
                "track_id": 20,
                "mask_polygons": [_rect(3500, 100, 3839, 600)],
            }
        )
        frames.append({"frame_idx": fi, "detections": dets})
    with open(run / "frames.jsonl", "w", encoding="utf-8") as f:
        for fr in frames:
            f.write(json.dumps(fr) + "\n")
    base = [
        {
            "pred_item_id": f"T{t:05d}",
            "status": "confirmed",
            "category": c,
            "track_ids": str(t),
            "mean_conf": mc,
            "first_frame": a,
            "last_frame": b,
        }
        for t, c, mc, a, b in [
            (1, "cabinet", 0.6, 0, 3),
            (2, "cabinet", 0.6, 0, 3),
            (3, "cabinet", 0.6, 0, 3),
            (10, "sofa", 0.9, 0, 1),
            (11, "sofa", 0.7, 2, 3),
            (20, "chair", 0.7, 0, 3),
        ]
    ]
    write_csv(run / "items.csv", base, F)
    groups = [r for r in base if r["track_ids"] not in ("10", "11")] + [
        {
            "pred_item_id": "G00001",
            "status": "confirmed",
            "category": "sofa",
            "track_ids": "10;11",
            "mean_conf": 0.8,
            "first_frame": 0,
            "last_frame": 3,
        }
    ]
    write_csv(run / "relink.csv", groups, F)
    return run


def test_rules(tmp_path):
    run = _make_run(tmp_path)
    res = build_measurement_input(run, run / "relink.csv", "vid")
    vi, ex = res["video_input"], res["extra"]
    assert vi["pixel_rotation_ccw"] == 0
    assert vi["annotation_size_px"] == [1920, 1080]  # 긴 변 1920으로 축소
    assert ex["scale_from_original"] == 0.5
    sofa = [v for v in vi["views"] if v["track_id"] == "G00001"]
    assert len(sofa) == 4  # 끊긴 두 트랙이 그룹 ID 하나로
    assert all("mask_rle" in v and "mask_polygon_px" not in v for v in sofa)  # 두 조각 → RLE
    assert all(sum(v["mask_rle"]) == 1920 * 1080 for v in sofa)
    assert all(v["complete"] is False for v in sofa)
    chair = [v for v in vi["views"] if v["track_id"] == "T00020"]
    assert all(v["complete"] is False for v in chair)  # 가장자리 잘림
    assert all(v["bbox"]["x2"] <= 1920 for v in vi["views"])
    assert res["confidences"]["G00001"] == pytest.approx(0.8)  # 구성 트랙 conf 평균 (0.9, 0.7)
    # 붙박이장 3개는 측정 입력에서 빠지고(기본), 뺀 목록이 extra에 남는다
    assert {e["group"] for e in ex["excluded_builtin"]} == {"T00001", "T00002", "T00003"}
    assert not any(v["track_id"] in {"T00001", "T00002", "T00003"} for v in vi["views"])
    assert not set(res["confidences"]) & {"T00001", "T00002", "T00003"}
    assert ex["review_codes"] == {}
    assert ex["builtin_units"] and ex["builtin_units"][0]["items_sent_to_ai2"] == []


def test_builtin_mark_only_option(tmp_path):
    """exclude_builtin=False면 예전 합의(11-26)처럼 보내고 표시만 한다."""
    run = _make_run(tmp_path)
    res = build_measurement_input(run, run / "relink.csv", "vid", cfg={"exclude_builtin": False})
    ex = res["extra"]
    assert set(ex["review_codes"]) == {"T00001", "T00002", "T00003"}
    assert ex["excluded_builtin"] == []
    assert {"T00001", "T00002", "T00003"} <= {v["track_id"] for v in res["video_input"]["views"]}


def _add_needs_review(run: Path):
    """의자(20)를 needs_review로 바꾸고, 확신 낮은 작은 상자(30)·옷장 문짝(31)을 더한다."""
    extra = [(30, "box", [2000, 1700, 2100, 1800]), (31, "wardrobe", [2500, 0, 3300, 2000])]
    out = []
    for ln in (run / "frames.jsonl").read_text(encoding="utf-8").splitlines():
        fr = json.loads(ln)
        for t, c, box in extra:
            fr["detections"].append(
                {"category": c, "conf": 0.3, "box_xyxy": box, "track_id": t,
                 "mask_polygons": [_rect(*box)]}
            )
        out.append(json.dumps(fr))
    (run / "frames.jsonl").write_text("\n".join(out) + "\n", encoding="utf-8")
    for name in ("items.csv", "relink.csv"):
        rows = (run / name).read_text(encoding="utf-8-sig").splitlines()
        rows = [r.replace("confirmed,chair", "needs_review,chair") for r in rows]
        rows += ["T00030,needs_review,box,30,0.3,0,3", "T00031,needs_review,wardrobe,31,0.3,0,3"]
        (run / name).write_text("\n".join(rows) + "\n", encoding="utf-8")


def test_needs_review_filter(tmp_path):
    """확신 낮은 그룹: 수납 가구(붙박이장 문짝 의심)와 아주 작은 것은 거르고, 큰 의자는 보낸다."""
    run = _make_run(tmp_path)
    _add_needs_review(run)
    res = build_measurement_input(run, run / "relink.csv", "vid")
    ex = res["extra"]
    dropped = {d["group"]: d["reason"] for d in ex["dropped_needs_review"]}
    assert dropped == {"T00030": "too_small", "T00031": "storage_maybe_builtin"}
    assert "T00020" in res["confidences"] and ex["ai1_needs_review"] == ["T00020"]
    assert not {"T00030", "T00031"} & {v["track_id"] for v in res["video_input"]["views"]}
    off = build_measurement_input(run, run / "relink.csv", "vid",
                                  cfg={"review_filter": {}, "drop_labels": []})
    assert off["extra"]["dropped_needs_review"] == []
    assert {"T00030", "T00031"} <= set(off["confidences"])


def test_rle_roundtrip():
    m = np.zeros((3, 4), bool)
    m[0, 0] = m[1, 1:3] = True
    r = rle_row_major(m)
    assert r[0] == 0 and sum(r) == 12
    flat, val = [], False
    for n in r:
        flat += [val] * n
        val = not val
    assert np.array_equal(np.array(flat).reshape(3, 4), m)


@pytest.mark.skipif(
    not (TEAM_REPO / "ai" / "measurement" / "moving_contract.py").is_file(), reason="팀 레포 없음"
)
def test_team_contract_accepts(tmp_path):
    sys.path.insert(0, str(TEAM_REPO))
    from ai.measurement.moving_contract import MeasurementJob

    run = _make_run(tmp_path)
    res = build_measurement_input(run, run / "relink.csv", "vid")
    MeasurementJob.model_validate({"videos": [res["video_input"]]})


def test_select_views_limits_frames():
    """AI 2 측정 단계는 표시 프레임 180장까지만 받는다
    → 물건당 8장, 전체 100프레임 이하로 고른다."""
    from jimssak_ai1.ai2_adapter import select_views

    views, area = [], {}
    for g in range(30):  # 물건 30개가 600프레임 내내 보임
        for fi in range(600):
            views.append({"frame_index": fi, "track_id": f"G{g:05d}", "complete": fi % 7 != 0})
            area[(fi, f"G{g:05d}")] = float(fi % 13)
    out = select_views(views, area, per_item=8, max_frames=100)
    frames = {v["frame_index"] for v in out}
    per = {}
    for v in out:
        per[v["track_id"]] = per.get(v["track_id"], 0) + 1
    assert len(frames) <= 100
    assert set(per) == {f"G{g:05d}" for g in range(30)}  # 모든 물건이 남음
    assert max(per.values()) <= 8 and min(per.values()) >= 1
    assert all(v["complete"] for v in out)  # 구간 안에 잘리지 않은 장면이 있으면 그것을 고름


def test_kitchen_builtin_appliance_and_group_embeddings(tmp_path):
    """oven·dishwasher로 잡힌 것(인덕션·세탁기 등 주방 붙박이)은 빼고, 그룹별 외형 특징을 남긴다."""
    run = _make_run(tmp_path)
    rows = []
    for ln in (run / "frames.jsonl").read_text(encoding="utf-8").splitlines():
        fr = json.loads(ln)
        fr["detections"].append({"category": "oven", "conf": 0.6,
                                 "box_xyxy": [2900, 1600, 3300, 2100],
                                 "track_id": 40, "mask_polygons": [_rect(2900, 1600, 3300, 2100)]})
        rows.append(json.dumps(fr))
    (run / "frames.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")
    for name in ("items.csv", "relink.csv"):
        with open(run / name, "a", encoding="utf-8") as f:
            f.write("T00040,confirmed,oven,40,0.6,0,3\n")
    z = {"T00010": np.array([1.0, 0, 0]), "T00011": np.array([0.8, 0.6, 0]),
         "T00020": np.array([0, 0, 2.0])}
    np.savez(run / "emb.npz", **z)
    res = build_measurement_input(run, run / "relink.csv", "vid", embeddings_npz=run / "emb.npz")
    ex = res["extra"]
    oven = [e for e in ex["excluded_builtin"] if e["group"] == "T00040"]
    assert oven and oven[0]["reasons"] == ["kitchen_builtin_appliance"] and oven[0]["unit"] is None
    assert "T00040" not in res["confidences"]
    emb = ex["group_embeddings"]
    assert set(emb) == {"G00001", "T00020"}  # 보낸 그룹만(붙박이장·오븐 제외)
    assert np.linalg.norm(emb["G00001"]) == pytest.approx(1.0, abs=1e-4)
    assert emb["T00020"] == pytest.approx([0.0, 0.0, 1.0])


def test_drop_labels_box(tmp_path):
    """상자는 가구가 아니라 목록에 넣지 않는다(확신이 높아도)."""
    run = _make_run(tmp_path)
    _add_needs_review(run)
    for name in ("items.csv", "relink.csv"):
        p = run / name
        p.write_text(p.read_text(encoding="utf-8-sig").replace("T00030,needs_review,box",
                                                               "T00030,confirmed,box"),
                     encoding="utf-8")
    res = build_measurement_input(run, run / "relink.csv", "vid")
    assert res["extra"]["dropped_labels"] == [{"group": "T00030", "category": "box",
                                              "reason": "not_furniture"}]
    assert "T00030" not in res["confidences"]


def test_ceiling_light_is_dropped_but_standing_lamp_is_kept(tmp_path):
    """화면 맨 위에 붙어 위쪽에서 끝나는 조명(천장 조명)만 빼고, 아래까지 내려오는 스탠드는 둔다."""
    run = _make_run(tmp_path)
    rows = []
    for ln in (run / "frames.jsonl").read_text(encoding="utf-8").splitlines():
        fr = json.loads(ln)
        fr["detections"] += [
            {"category": "lamp", "conf": 0.4, "box_xyxy": [1000, 0, 1600, 150], "track_id": 50,
             "mask_polygons": [_rect(1000, 0, 1600, 150)]},
            {"category": "lamp", "conf": 0.5, "box_xyxy": [3000, 0, 3300, 1400], "track_id": 51,
             "mask_polygons": [_rect(3000, 0, 3300, 1400)]},
        ]
        rows.append(json.dumps(fr))
    (run / "frames.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")
    for name in ("items.csv", "relink.csv"):
        with open(run / name, "a", encoding="utf-8") as f:
            f.write("T00050,confirmed,lamp,50,0.4,0,3\nT00051,confirmed,lamp,51,0.5,0,3\n")
    res = build_measurement_input(run, run / "relink.csv", "vid")
    ceiling = {"group": "T00050", "category": "lamp", "reason": "ceiling_fixture"}
    assert ceiling in res["extra"]["dropped_labels"]
    assert "T00050" not in res["confidences"] and "T00051" in res["confidences"]
