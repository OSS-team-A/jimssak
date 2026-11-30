import csv
import json
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments" / "size-estimation"))
import ai1_end_to_end as e2e  # noqa: E402

from ai.measurement.arkit_capture import make_job  # noqa: E402
from ai.measurement.moving_contract import MeasurementJob  # noqa: E402
from ai.measurement.moving_video import _shape_mask  # noqa: E402
from ai.tests.test_arkitscenes_jobs import CORNERS, FakeSource, orbit  # noqa: E402
from ai.training.arkitscenes_jobs import (  # noqa: E402
    plan_capture,
    relative_to_manifest,
    write_capture,
)


def test_rle_round_trips_through_shape_mask():
    mask = np.zeros((4, 5), np.uint8)
    mask[1:3, 2:4] = 1
    view = type("V", (), {"mask_polygon_px": None, "mask_rle": e2e.rle(mask), "bbox": None})
    assert (_shape_mask(view, mask.shape) == mask).all()
    mask[0, 0] = 1
    view.mask_rle = e2e.rle(mask)
    assert view.mask_rle[0] == 0 and (_shape_mask(view, mask.shape) == mask).all()


def fake_ai1(clip, extra=True):
    """AI 1 run that finds the ground-truth object (as one polygon per frame) plus a ghost."""
    def run(video, folder, weights, device, python):
        run_dir = folder / "replay" / "run"
        (run_dir / "relink").mkdir(parents=True, exist_ok=True)
        width, height = clip.annotation_size_px
        (run_dir / "run_manifest.json").write_text(json.dumps(
            {"video": {"decoded_width": width, "decoded_height": height}}))
        records = []
        for view in clip.views:
            mask = _shape_mask(view, (height, width))
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            polygon = max(contours, key=cv2.contourArea)[:, 0, :].tolist()
            x, y, w, h = cv2.boundingRect(mask)
            dets = [{"track_id": 1, "category": "table", "box_xyxy": [x, y, x + w, y + h],
                     "mask_area_px": int(mask.sum()), "mask_polygons": [polygon]}]
            if extra:
                dets.append({"track_id": 2, "category": "chair", "box_xyxy": [0, 0, 10, 10],
                             "mask_area_px": 100, "mask_polygons": [[[0, 0], [10, 0], [10, 10]]]})
            records.append({"frame_idx": view.frame_index, "detections": dets})
        (run_dir / "frames.jsonl").write_text("\n".join(map(json.dumps, records)))
        with (run_dir / "relink" / "items.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, ["pred_item_id", "status", "category", "mean_conf",
                                             "track_ids"])
            writer.writeheader()
            writer.writerow({"pred_item_id": "G1", "status": "confirmed", "category": "table",
                             "mean_conf": "0.8", "track_ids": "1"})
            writer.writerow({"pred_item_id": "G2", "status": "confirmed", "category": "chair",
                             "mean_conf": "0.6", "track_ids": "2"})
        return run_dir
    return run


def test_end_to_end_matches_ai1_items_and_reports_both_runs(tmp_path, monkeypatch):
    from ai.measurement import moving_video

    class Depth:
        device = "cpu"
        family = "depth-anything-v2"

        def __init__(self, *args, **kwargs):
            self.torch = type("T", (), {"set_num_threads": staticmethod(lambda n: None)})

        def __call__(self, image, turns):
            return np.full(image.shape[:2], 2.0, np.float32)

    monkeypatch.setattr(moving_video, "MetricDepth", Depth)
    monkeypatch.chdir(tmp_path)
    output = Path("set")
    frames = orbit()
    written, observed = plan_capture(frames, CORNERS, views=3)
    metadata, observations = write_capture(
        output / "scan-abc", "scan-abc", frames, written, observed, FakeSource(), "uid1",
        "table", CORNERS)
    videos = make_job(metadata, observations, output / "scan-abc" / "capture.avi",
                      compare=True).videos
    (output / "job.json").write_text(
        MeasurementJob(videos=relative_to_manifest(videos, output)).model_dump_json())
    (output / "truth.json").write_text(json.dumps({"tracks": [
        {"video_id": v.video_id, "track_id": "uid1",
         "dimensions_cm": {"width": 60, "depth": 40, "height": 70}} for v in videos]}))
    monkeypatch.setattr(e2e, "run_ai1", fake_ai1(videos[1]))

    assert e2e.main([str(output), "--weights", "w.pt", "--output", "out"]) == 0
    report = json.loads(Path("out/report.json").read_text())
    assert report["failed_replays"] == 0
    assert report["recognition"]["found"] == 1 and report["recognition"]["truth_objects"] == 1
    assert report["recognition"]["mean_mask_iou"] > 0.9
    assert report["recognition"]["extra_ai1_items"] == 1
    assert set(report["sizes"]["raw"]["arkit"]["runs"]) == {"gt-mask", "ai1"}
    assert report["sizes"]["raw"]["arkit"]["runs"]["ai1"]["coverage"] > 0


def test_report_survives_when_ai1_matches_nothing(tmp_path, monkeypatch):
    from ai.measurement import moving_video

    class Depth:
        device = "cpu"
        family = "depth-anything-v2"

        def __init__(self, *args, **kwargs):
            self.torch = type("T", (), {"set_num_threads": staticmethod(lambda n: None)})

        def __call__(self, image, turns):
            return np.full(image.shape[:2], 2.0, np.float32)

    monkeypatch.setattr(moving_video, "MetricDepth", Depth)
    monkeypatch.chdir(tmp_path)
    output = Path("set")
    frames = orbit()
    written, observed = plan_capture(frames, CORNERS, views=3)
    metadata, observations = write_capture(
        output / "scan-abc", "scan-abc", frames, written, observed, FakeSource(), "uid1",
        "table", CORNERS)
    videos = make_job(metadata, observations, output / "scan-abc" / "capture.avi",
                      compare=True).videos
    (output / "job.json").write_text(
        MeasurementJob(videos=relative_to_manifest(videos, output)).model_dump_json())
    (output / "truth.json").write_text(json.dumps({"tracks": [
        {"video_id": v.video_id, "track_id": "uid1",
         "dimensions_cm": {"width": 60, "depth": 40, "height": 70}} for v in videos]}))
    ghost_only = fake_ai1(videos[1].model_copy(update={"views": videos[1].views[:1]}))

    def run(video, folder, weights, device, python):
        run_dir = ghost_only(video, folder, weights, device, python)
        lines = (run_dir / "frames.jsonl").read_text().splitlines()
        records = [json.loads(line) for line in lines]
        for record in records:  # keep only the ghost item
            record["detections"] = [d for d in record["detections"] if d["track_id"] == 2]
        (run_dir / "frames.jsonl").write_text("\n".join(map(json.dumps, records)))
        return run_dir

    monkeypatch.setattr(e2e, "run_ai1", run)
    assert e2e.main([str(output), "--weights", "w.pt", "--output", "out"]) == 0
    report = json.loads(Path("out/report.json").read_text())
    assert report["recognition"]["found"] == 0
    assert "uid1" not in report["per_replay"][0]["matched"]
