"""Size error by furniture type and axis, measured the deployed way (rooms held out).

Repeats ``learned_correction.cross_validate`` (leave one room out: trees, error model and
size distributions all fitted without the held-out room) but keeps every dimension, so the
error can be split by label and axis. Also reports the median, which outliers move less.

    PYTHONPATH=. python experiments/size-estimation/per_label_errors.py \
        --set outputs/dev-eval-200 --set outputs/train-eval-400 \
        --metadata outputs/arkit-depth-fix/metadata.csv \
        --objects outputs/arkitscenes-dev-objects.csv --evaluate dev-eval-200 \
        --output experiments/size-estimation/results/per-label-errors.json
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from ai.measurement import calibration, size_prior
from ai.measurement.learned_correction import _corrected, fit, load_rows


def held_out_errors(rows, evaluate, objects, rooms):
    """One record per dimension of the evaluated set: label, axis, actual, raw and final."""
    held_rows = [r for r in rows if r["source"] == evaluate]
    records = []
    for held in sorted({r["room"] for r in held_rows}):
        test = [r for r in held_rows if r["room"] == held]
        train = [r for r in rows if r["room"] != held]
        sizes = size_prior.size_distributions(
            [o for o in objects if rooms.get(o["scan"], f"scan-{o['scan']}") != held])
        model = fit(train)
        by_track = defaultdict(list)
        for r in _corrected(model, test):
            by_track[(r["video_id"], r["track_id"], r["label"])].append(r)
        for (_, _, label), group in by_track.items():
            measured = {r["axis"]: r["calibrated"] for r in group}
            final = (size_prior.posterior(measured, sizes[label], model["errors"]["rgb"])
                     if label in sizes else measured)
            for r in group:
                records.append({"label": label, "axis": r["axis"], "actual": r["actual"],
                                "raw_error": abs(r["estimate"] - r["actual"]),
                                "error": abs(final[r["axis"]] - r["actual"])})
    return records


def summary(records):
    errors = np.array([r["error"] for r in records])
    raw = np.array([r["raw_error"] for r in records])
    actual = np.array([r["actual"] for r in records])
    return {"dimensions": len(records),
            "objects_approx": round(len(records) / 3),
            "mean_true_cm": round(float(actual.mean()), 1),
            "raw_mae_cm": round(float(raw.mean()), 1),
            "mae_cm": round(float(errors.mean()), 1),
            "median_cm": round(float(np.median(errors)), 1),
            "within_10cm": round(float(np.mean(errors <= 10)), 2),
            "within_10pct": round(float(np.mean(errors <= 0.1 * actual)), 2)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--set", type=Path, action="append", required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--objects", type=Path, required=True)
    parser.add_argument("--evaluate", required=True, help="folder name of the evaluated --set")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    rooms = calibration.rooms_from_metadata(args.metadata)
    rows = [row for folder in args.set for row in load_rows(folder, rooms)]
    with args.objects.open(newline="") as handle:
        objects = [dict(r, width=float(r["width_cm"]), depth=float(r["depth_cm"]),
                        height=float(r["height_cm"])) for r in csv.DictReader(handle)]
    records = held_out_errors(rows, args.evaluate, objects, rooms)
    by_label, by_axis = defaultdict(list), defaultdict(list)
    for r in records:
        by_label[r["label"]].append(r)
        by_axis[r["axis"]].append(r)
    report = {"all": summary(records),
              "by_axis": {k: summary(v) for k, v in by_axis.items()},
              "by_label": {k: summary(v) for k, v in
                           sorted(by_label.items(), key=lambda item: -len(item[1]))}}
    args.output.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")
    print(f"{'':12} {'n':>4} {'true':>6} {'raw':>6} {'mean':>6} {'median':>6} "
          f"{'<=10cm':>7} {'<=10%':>6}")
    for name, s in [("all", report["all"]), *report["by_axis"].items(),
                    *report["by_label"].items()]:
        print(f"{name:12} {s['dimensions']:>4} {s['mean_true_cm']:>6} {s['raw_mae_cm']:>6} "
              f"{s['mae_cm']:>6} {s['median_cm']:>6} {s['within_10cm']:>7} "
              f"{s['within_10pct']:>6}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
