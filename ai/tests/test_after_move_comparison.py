from types import SimpleNamespace

from ai.measurement.moving_contract import VideoInput
from ai.service import comparison, photos


def rec(tracks, embeddings=None, size=(1080, 1920)):
    """tracks: {track_id: (label, [(frame, (x1, y1, x2, y2)), ...])}"""
    views = [{"frame_index": f, "track_id": t, "label": label,
              "bbox": {"x1": b[0], "y1": b[1], "x2": b[2], "y2": b[3]}}
             for t, (label, shots) in tracks.items() for f, b in shots]
    clip = VideoInput.model_validate({"video_id": "v", "path": "v.mp4",
                                      "annotation_size_px": list(size), "views": views})
    r = SimpleNamespace(video=clip, confidences={})
    r.ai1_extra = {"group_embeddings": embeddings or {}}
    return r


def job(*items):
    return {"comparison_id": "cmp_1", "after_video_id": "after", "items": list(items)}


def listed(item_id, label, track_id=None, quantity=1, snapshots=()):
    return {"item_id": item_id, "label": label, "label_ko": label, "quantity": quantity,
            "dimensions_cm": {}, "track_id": track_id, "snapshots": list(snapshots)}


CHAIR_A, CHAIR_B, CHAIR_C = [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]


def test_same_item_found_and_swapped_item_missing():
    before = rec({"T1": ("chair", [(10, (0, 0, 300, 600))]),
                  "T2": ("chair", [(20, (400, 0, 700, 600))])},
                 {"T1": CHAIR_A, "T2": CHAIR_B})
    # After the move: chair A again, and a different chair (C) instead of B.
    after = rec({"G1": ("chair", [(5, (0, 0, 300, 600))]),
                 "G2": ("chair", [(30, (400, 0, 700, 600))])},
                {"G1": [0.98, 0.1, 0.0], "G2": CHAIR_C})
    body = comparison.compare(job(listed("item-1", "chair", "T1"), listed("item-2", "chair", "T2")),
                              before, after, before_fps=30, after_fps=30)
    got = {i["item_id"]: i["result"] for i in body["items"]}
    assert got == {"item-1": "ok", "item-2": "missing"}
    ok = body["items"][0]
    assert ok["after_snapshots"] and ok["after_snapshots"][0]["frame_index"] == 5
    assert "같은" in ok["reasons"][0]
    assert body["status"] == "completed" and body["video"] == {"video_id": "after"}


def test_item_located_by_its_photo_when_track_ids_differ():
    before = rec({"X9": ("desk", [(40, (100, 900, 900, 1500))])}, {"X9": CHAIR_A})
    after = rec({"G5": ("desk", [(12, (120, 880, 880, 1480))])}, {"G5": CHAIR_A})
    shot = photos.snapshot(before.video.views[0], (1080, 1920), 30)
    body = comparison.compare(job(listed("item-3", "desk", "T00007", snapshots=[shot])),
                              before, after, before_fps=30, after_fps=30)
    assert body["items"][0]["result"] == "ok"


def test_quantity_user_items_and_kind_only_pairing():
    before = rec({"T1": ("box", [(1, (0, 0, 100, 100))]), "T2": ("box", [(2, (200, 0, 300, 100))])})
    after = rec({"G1": ("box", [(1, (0, 0, 100, 100))])})
    body = comparison.compare(job(listed("item-1", "box", "T1", quantity=2),
                                  listed("item-u", None)),
                              before, after, before_fps=30, after_fps=30)
    box, user = body["items"]
    assert box["result"] == "missing" and "2개 중 1개" in box["reasons"][0]
    assert user["result"] == "missing" and user["reasons"] == [comparison.USER_ITEM_REASON]
    assert body["warnings"] == ["paired_by_kind_only"]


def test_photo_picks_the_clearest_frame_and_crops_around_it():
    size = (1080, 1920)
    clip = rec({"T1": ("sofa", [(1, (0, 0, 300, 300)),          # cut off at the edge
                                (50, (200, 500, 800, 1100)),    # large and whole
                                (90, (300, 600, 500, 800))])}).video
    frames = photos.views_by_track(clip.views)["T1"]
    shots = photos.snapshots(frames, size, 30.0)
    assert 50 in [s["frame_index"] for s in shots]  # the whole, large view is always shown
    assert len(shots) == 3
    shot = photos.snapshot(frames[50], size, 30.0)
    x1, y1, x2, y2 = shot["bbox"]
    assert x1 <= 200 and y1 <= 500 and x2 >= 800 and y2 >= 1100  # room around the item
    assert 0 <= x1 and x2 <= 1080 and y2 <= 1920
    assert shot["frame_size"] == [1080, 1920] and len(shot["outline"]) == 4
    assert shot["time_ms"] == round(50 / 30 * 1000)


def test_korean_particles():
    assert comparison.josa("냉장고", "을/를") == "냉장고를"
    assert comparison.josa("책상", "을/를") == "책상을"
    assert comparison.josa("선반", "은/는") == "선반은"
    assert comparison.josa("TV", "을/를") == "TV를"


# --- damage check of items found again -------------------------------------------------


def _scratch(conf):
    return [{"kind": "scratch", "confidence": conf, "box": [0, 0, 10, 10]}]


def test_new_damage_only_when_not_seen_before():
    from ai.service import damage

    # Seen after the move only → new.
    new = damage.judge([[], []], [(5, _scratch(0.6)), (9, [])])
    assert new == damage.NewDamage(kinds=("scratch",), confidence=0.6, frame_index=5)
    # The same kind already on a before-move photo → not new.
    assert damage.judge([_scratch(0.4)], [(5, _scratch(0.9))]) is None
    # Below the operating point (0.25) → ignored on both sides.
    assert damage.judge([[]], [(5, _scratch(0.2))]) is None
    assert damage.judge([_scratch(0.2)], [(5, _scratch(0.5))]).kinds == ("scratch",)


def _video(path, frames=40, size=(320, 240)):
    import cv2
    import numpy as np

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, size)
    for i in range(frames):
        frame = np.full((size[1], size[0], 3), 40 + i, np.uint8)
        writer.write(frame)
    writer.release()
    return path


def test_damaged_item_is_changed_and_others_stay_ok(tmp_path):
    from ai.service import damage

    size = (320, 240)
    before = rec({"T1": ("chair", [(10, (10, 10, 150, 200))]),
                  "T2": ("desk", [(20, (160, 10, 310, 200))])},
                 {"T1": CHAIR_A, "T2": CHAIR_B}, size=size)
    after = rec({"G1": ("chair", [(12, (12, 12, 150, 200))]),
                 "G2": ("desk", [(25, (160, 12, 310, 200))])},
                {"G1": CHAIR_A, "G2": CHAIR_B}, size=size)
    calls = []

    def detect(crops):
        # A fake detector, called once per video in the order of the items: the chair's
        # photo from the after-move video has a scratch.
        calls.append([c.shape for c in crops])
        return [_scratch(0.7) if len(calls) == 2 and i == 0 else [] for i in range(len(crops))]

    checker = damage.Checker(_video(tmp_path / "b.avi"), _video(tmp_path / "a.avi"), detect)
    body = comparison.compare(job(listed("item-1", "chair", "T1"), listed("item-2", "desk", "T2")),
                              before, after, before_fps=10, after_fps=10, damage=checker)
    got = {i["item_id"]: i for i in body["items"]}
    assert got["item-1"]["result"] == "changed" and got["item-2"]["result"] == "ok"
    assert "긁힘이 보여요" in got["item-1"]["reasons"][1]
    assert got["item-1"]["after_snapshots"][0]["frame_index"] == 12
    assert body["warnings"] == []
    # Tight crops of the item (plus a 5% margin), not the wider photo crop.
    assert len(calls) == 2 and calls[1][0][:2] == (208, 152)  # (12..200, 12..150) + 5%


def test_failed_damage_check_keeps_items_ok():
    before = rec({"T1": ("chair", [(10, (0, 0, 300, 600))])}, {"T1": CHAIR_A})
    after = rec({"G1": ("chair", [(5, (0, 0, 300, 600))])}, {"G1": CHAIR_A})

    def broken(*_):
        raise RuntimeError("no model")

    body = comparison.compare(job(listed("item-1", "chair", "T1")), before, after,
                              before_fps=30, after_fps=30, damage=broken)
    assert body["items"][0]["result"] == "ok"
    assert body["warnings"] == ["damage_not_checked"]


def test_no_damage_check_without_weights(monkeypatch, tmp_path):
    from ai.service import damage

    monkeypatch.delenv(damage.WEIGHTS_ENV, raising=False)
    assert damage.from_env(tmp_path / "b.mp4", tmp_path / "a.mp4") is None
