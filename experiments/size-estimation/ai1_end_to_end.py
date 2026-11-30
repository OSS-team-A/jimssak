"""Measure ARKitScenes replays with AI 1's masks instead of the ground-truth masks.

The development set (``ai.training.arkitscenes_jobs``) measures each object on masks made
from its 3D ground-truth box, which leaves recognition errors out. This script runs AI 1
(segmentation, tracking, reappearance linking) on the same replay videos, matches AI 1's
items to the ground-truth objects by mask overlap, and measures both versions the same way:

    PYTHONPATH=. python experiments/size-estimation/ai1_end_to_end.py outputs/dev-eval-200 \
        --weights weights/B1_yolo11s-seg_best.pt --device mps --limit 40 \
        --output outputs/ai1-e2e

The report has the recognition numbers (ground-truth objects found, mask IoU, extra items)
and the size errors of ``gt-mask`` and ``ai1`` runs, before (``raw``) and after the deployed
service corrections (``deployed``). Errors are averaged over the dimensions both runs
measured; ``cover`` shows the objects AI 1 missed. The deployed corrections were fitted on
the 200 development scenes, so ``deployed`` numbers there are optimistic for both runs; the
difference between the runs is what this script is for.
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from ai.measurement import calibration, learned_correction, size_prior, standard_sizes
from ai.measurement.arkit_capture import ARCaptureMetadata, CaptureObservations, make_job
from ai.measurement.moving_contract import MeasurementJob, MeasurementResponse, ObjectView
from ai.measurement.moving_video import _shape_mask, estimate_job
from ai.service import ai1_adapter, pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_dev import collect, summarize, table  # noqa: E402
from score_moving_video import EvaluationTruth  # noqa: E402

# Mean mask IoU, over the frames where both masks exist, that an AI 1 item needs to count
# as a ground-truth object. The ground-truth masks are LiDAR points inside the 3D box, so
# they are often smaller than a full silhouette and a true match rarely goes above 0.6.
MIN_IOU = 0.3
FAMILY = pipeline.SERVICE_DEPTH_MODEL


def write_upright(source: Path, target: Path, turns: int) -> tuple[int, int]:
    """Copy the replay with frames turned upright, as a phone would show them to AI 1."""
    capture = cv2.VideoCapture(str(source))
    fps = capture.get(cv2.CAP_PROP_FPS) or 5.0
    writer = None
    size = None
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frame = np.ascontiguousarray(np.rot90(frame, turns))
        if writer is None:
            size = (frame.shape[1], frame.shape[0])
            target.parent.mkdir(parents=True, exist_ok=True)
            writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        writer.write(frame)
    capture.release()
    if writer is None:
        raise RuntimeError(f"No frames in {source}")
    writer.release()
    return size


def run_ai1(video: Path, folder: Path, weights: Path, device: str, python: str) -> Path:
    """AI 1 on every frame (replays are already sparse); reuses a finished run."""
    run_dir = folder / "replay" / "run"
    if (run_dir / "relink" / "items.csv").exists():
        return run_dir
    ai1_adapter._run([
        python, "infer.py", "--video", str(video.resolve()), "--video-id", "replay",
        "--label", "replay", "--run-name", "run", "--weights", str(weights.resolve()),
        "--device", device, "--output-root", str(folder.resolve()), "--no-video",
        "--vid-stride", "1",
    ])
    ai1_adapter._run([python, "link_reappearance.py", "--run", str(run_dir.resolve()),
                      "--out-name", "relink"])
    return run_dir


def item_masks(run_dir: Path, shape: tuple[int, int], scale: tuple[float, float]):
    """item id -> frame -> mask, for every listed AI 1 item (all frames, not just views)."""
    with open(run_dir / "relink" / "items.csv", newline="", encoding="utf-8") as handle:
        items = [row for row in csv.DictReader(handle)
                 if row.get("status") in ai1_adapter.LISTED and row.get("category")]
    owner = {int(t): row["pred_item_id"] for row in items
             for t in str(row.get("track_ids", "")).split(";") if t.strip()}
    masks = defaultdict(dict)
    for line in (run_dir / "frames.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        for det in record.get("detections") or record.get("dets") or []:
            item = owner.get(det.get("track_id"))
            if item is None or not det.get("mask_polygons"):
                continue
            mask = masks[item].get(int(record["frame_idx"]))
            if mask is None:
                mask = masks[item][int(record["frame_idx"])] = np.zeros(shape, np.uint8)
            for polygon in det["mask_polygons"]:
                points = np.asarray(polygon, float) * scale
                if len(points) >= 3:
                    cv2.fillPoly(mask, [np.rint(points).astype(np.int32)], 1)
    return masks


def rle(mask: np.ndarray) -> list[int]:
    """Run lengths starting with background, as ``ObjectView.mask_rle`` expects."""
    flat = mask.ravel().astype(np.uint8)
    bounds = np.r_[0, np.flatnonzero(np.diff(flat)) + 1, flat.size]
    counts = np.diff(bounds).tolist()
    return [0] + counts if flat[0] else counts


def present(response: MeasurementResponse, truth: EvaluationTruth) -> EvaluationTruth | None:
    """Truth rows the run measured (AI 1 misses objects; those count against coverage)."""
    measured = {(clip.video_id, obj.track_id) for clip in response.videos for obj in clip.objects}
    tracks = [t for t in truth.tracks if (t.video_id, t.track_id) in measured]
    return EvaluationTruth(tracks=tracks) if tracks else None


def overlaps(truth_views: dict[str, list[ObjectView]], masks, shape):
    """(mean IoU over shared frames, shared frames, item, track) for every pair that meets."""
    scores = []
    for track, views in truth_views.items():
        truth_masks = [(v.frame_index, _shape_mask(v, shape)) for v in views]
        for item, frames in masks.items():
            ious = []
            for frame, truth_mask in truth_masks:
                found = frames.get(frame)
                if found is None or truth_mask is None:
                    continue
                union = np.logical_or(found, truth_mask).sum()
                ious.append(np.logical_and(found, truth_mask).sum() / union if union else 0.0)
            if ious:
                scores.append((float(np.mean(ious)), len(ious), item, track))
    return sorted(scores, reverse=True)


def match(scores) -> dict[str, tuple[str, float]]:
    """AI 1 item -> (ground-truth track, mean IoU), one-to-one, best overlaps first."""
    matched, used = {}, set()
    for iou, _, item, track in scores:
        if iou < MIN_IOU or item in matched or track in used:
            continue
        matched[item] = (track, iou)
        used.add(track)
    return matched


def ai1_capture(clip, set_dir: Path, work: Path, args) -> tuple[list, dict]:
    """The AI 1 versions (-rgb and ARKit) of one replay, and its recognition numbers."""
    folder = (set_dir / clip.path).parent
    meta = ARCaptureMetadata.model_validate_json((folder / "camera.json").read_text())
    width, height = clip.annotation_size_px
    shape = (height, width)
    upright = work / clip.video_id / "upright.mp4"
    if not upright.exists():
        write_upright(set_dir / clip.path, upright, meta.pixel_rotation_ccw)
    run_dir = run_ai1(upright, work / clip.video_id, args.weights, args.device, args.python)
    recognition = ai1_adapter.from_run(run_dir, upright, run_dir / "relink")
    ai1_w, ai1_h = recognition.video.annotation_size_px
    scale = (width / ai1_w, height / ai1_h)
    truth_views = defaultdict(list)
    for view in clip.views:
        truth_views[view.track_id].append(view)
    scores = overlaps(truth_views, item_masks(run_dir, shape, scale), shape)
    matched = match(scores)
    labels = {v.track_id: v.label for v in recognition.video.views}
    stats = {"video_id": clip.video_id, "truth_objects": len(truth_views),
             "truth_labels": sorted({v.label for v in clip.views}),
             "ai1_items": len(labels), "ai1_labels": sorted(set(labels.values())),
             "matched": {track: round(iou, 3) for track, iou in matched.values()},
             # Best overlap per ground-truth object, matched or not, to see near misses.
             "best": {track: {"item": item, "label": labels.get(item), "iou": round(iou, 3),
                              "frames": frames}
                      for iou, frames, item, track in reversed(scores)}}
    views = []
    for view in recognition.video.views:
        track = matched.get(view.track_id, (f"ai1-{view.track_id}", 0))[0]
        data = view.model_dump(exclude_none=True) | {"track_id": track}
        if "mask_polygon_px" in data:
            data["mask_polygon_px"] = [[x * scale[0], y * scale[1]]
                                       for x, y in data["mask_polygon_px"]]
        elif "mask_rle" in data and scale != (1.0, 1.0):
            mask = _shape_mask(view, (ai1_h, ai1_w))
            data["mask_rle"] = rle(cv2.resize(mask, (width, height),
                                              interpolation=cv2.INTER_NEAREST))
        views.append(data)
    if not views:
        return [], stats
    observations = CaptureObservations(annotation_size_px=(width, height), views=views)
    job = make_job(meta, observations, (set_dir / clip.path).resolve(), compare=True)
    return job.videos[:2], stats


def deployed(response: MeasurementResponse) -> MeasurementResponse:
    """The service's corrections after measurement (``ai.service.pipeline.analyze``)."""
    factors = pipeline.load_calibration(FAMILY)
    learned = pipeline.load_learned(FAMILY)
    prior = pipeline.load_size_prior(FAMILY)
    if learned is not None:
        response = learned_correction.apply(response, learned)
    if factors is not None:
        response = calibration.apply(
            response, factors,
            skip_kinds=frozenset({learned_correction.KIND}) if learned else frozenset())
    if prior is not None and learned is not None:
        prior = {**prior, "errors": {**prior["errors"], **learned["errors"]}}
    if prior is not None:
        response = size_prior.apply(response, prior, skip=standard_sizes.catalog_labels("kr"))
    return standard_sizes.snap(response, "kr")


def measure(job: MeasurementJob, path: Path, args) -> MeasurementResponse:
    if path.exists():
        return MeasurementResponse.model_validate_json(path.read_text())
    result = estimate_job(job, model_override=FAMILY, device=args.device_depth)
    path.write_text(result.model_dump_json(indent=1) + "\n")
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("set", type=Path, help="folder with job.json and truth.json")
    parser.add_argument("--weights", type=Path, required=True, help="AI 1 weights (.pt)")
    parser.add_argument("--device", default="cpu", help="AI 1 device: cpu, mps or cuda:0")
    parser.add_argument("--device-depth", default="auto", help="depth model device")
    parser.add_argument("--python", default=sys.executable, help="Python with AI 1's packages")
    parser.add_argument("--limit", type=int, help="first N replays only (quick check)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    job = MeasurementJob.model_validate_json((args.set / "job.json").read_text())
    truth = EvaluationTruth.model_validate_json((args.set / "truth.json").read_text())
    arkit = [clip for clip in job.videos if clip.capture_poses]
    arkit = arkit[:args.limit] if args.limit else arkit
    work = args.output / "ai1"
    args.output.mkdir(parents=True, exist_ok=True)

    truth_videos, ai1_videos, recognition = [], [], []
    for number, clip in enumerate(arkit, 1):
        try:
            videos, stats = ai1_capture(clip, args.set, work, args)
        except Exception as error:  # one bad replay should not stop the run
            # Count its objects as missed: "no furniture found" is a recognition result too.
            stats = {"video_id": clip.video_id, "error": str(error)[-500:],
                     "truth_objects": len({view.track_id for view in clip.views}),
                     "truth_labels": sorted({view.label for view in clip.views})}
            videos = []
        recognition.append(stats)
        ai1_videos += videos
        rgb = next((c for c in job.videos if c.video_id == f"{clip.video_id}-rgb"), None)
        truth_videos += [c.model_copy(update={"path": (args.set / c.path).resolve()})
                         for c in (rgb, clip) if c is not None]
        print(f"[{number}/{len(arkit)}] {clip.video_id}: "
              f"{len(stats.get('matched', {}))}/{stats.get('truth_objects', '?')} found"
              + (f" (error: {stats['error'][:80]})" if "error" in stats else ""), flush=True)

    ids = {clip.video_id for clip in truth_videos}
    subset = EvaluationTruth(tracks=[t for t in truth.tracks if t.video_id in ids])
    (args.output / "truth.json").write_text(subset.model_dump_json(indent=1) + "\n")
    runs = {}
    for name, videos in (("gt-mask", truth_videos), ("ai1", ai1_videos)):
        if not videos:
            continue
        raw = measure(MeasurementJob(videos=videos), args.output / f"{name}-raw.json", args)
        runs[name] = {"raw": raw, "deployed": deployed(raw)}
        (args.output / f"{name}-deployed.json").write_text(
            runs[name]["deployed"].model_dump_json(indent=1) + "\n")

    found = [len(s.get("matched", {})) for s in recognition]
    objects = [s.get("truth_objects", 0) for s in recognition]
    ious = [iou for s in recognition for iou in s.get("matched", {}).values()]
    report = {
        "replays": len(recognition),
        "failed_replays": sum("error" in s for s in recognition),
        "recognition": {
            "truth_objects": sum(objects), "found": sum(found),
            "found_share": sum(found) / sum(objects) if sum(objects) else None,
            "mean_mask_iou": float(np.mean(ious)) if ious else None,
            "extra_ai1_items": sum(max(0, s.get("ai1_items", 0) - len(s.get("matched", {})))
                                   for s in recognition),
        },
        "sizes": {stage: summarize({name: collect(r[stage], kept)
                                    for name, r in runs.items()
                                    if (kept := present(r[stage], subset))}, subset)
                  for stage in ("raw", "deployed")},
        "per_replay": recognition,
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report["recognition"], indent=1))
    if "ai1" not in {name for section in report["sizes"].values()
                     for source in section.values() for name in source.get("runs", {})}:
        print("\nAI 1 matched no ground-truth object, so there are no AI 1 sizes to compare.")
    for stage, section in report["sizes"].items():
        print(f"\n=== {stage} ===" + table(section))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
