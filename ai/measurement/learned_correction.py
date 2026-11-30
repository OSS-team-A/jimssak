"""Learned size correction for plain phone video (gradient-boosted trees, numpy inference).

The per-axis calibration factors (``calibration.py``) scale every estimate of an axis by
the same number. The error of plain RGB video depends on more than the axis: the object's
label, its other dimensions, the measurement method and how many views it had. A small
gradient-boosted tree model predicts ``log(true / estimate)`` from those features.

Training needs scikit-learn (``pip install -e '.[train]'``). The fitted trees are written to
JSON, so the service reads them with numpy only.

    python -m ai.measurement.learned_correction fit \
        --set outputs/dev-eval-200 --set outputs/train-eval-400 \
        --metadata outputs/arkit-depth-fix/metadata.csv \
        --evaluate outputs/dev-eval-200 --size-prior \
        ai/measurement/calibration/size-prior-depth-anything-v2.json \
        --objects outputs/arkitscenes-dev-objects.csv \
        --output ai/measurement/calibration/learned-depth-anything-v2.json

Only RGB videos (no ARKit poses) are corrected; ARKit captures keep the calibration factors.
The JSON also carries the size-prior error model of the corrected estimates, taken from
out-of-fold predictions (whole rooms held out), so ``size_prior`` weighs them correctly.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from ai.measurement import calibration, size_prior
from ai.measurement.moving_contract import MeasurementResponse
from ai.measurement.refine import canonical_label

AXES = calibration.AXES
KIND = "rgb"
QUALIFIER = "size_learned_correction"
FORMAT = "jimssak-gbm-v1"


def _features(dimensions: dict, axis: str, label: str, method: str, views: int,
              labels: list[str], methods: list[str]) -> list[float]:
    """Feature row for one dimension. ``dimensions`` maps axis -> raw estimate (cm)."""
    own = dimensions[axis]
    return [
        math.log(own),
        *[math.log(dimensions[a]) if a in dimensions else math.nan for a in AXES],
        *[float(axis == a) for a in AXES],
        *[float(label == name) for name in labels],
        *[float(method == name) for name in methods],
        float(views),
        float(len(dimensions)),
    ]


def predict(model: dict, rows: np.ndarray) -> np.ndarray:
    """Sum of tree outputs plus the baseline, for an (n, features) array."""
    rows = np.asarray(rows, float)
    out = np.full(len(rows), model["baseline"], float)
    for tree in model["trees"]:
        feature, threshold = np.asarray(tree["feature"]), np.asarray(tree["threshold"])
        left, right = np.asarray(tree["left"]), np.asarray(tree["right"])
        missing_left, value = np.asarray(tree["missing_left"]), np.asarray(tree["value"])
        leaf = np.asarray(tree["leaf"])
        for i, row in enumerate(rows):
            node = 0
            while not leaf[node]:
                x = row[feature[node]]
                go_left = missing_left[node] if math.isnan(x) else x <= threshold[node]
                node = left[node] if go_left else right[node]
            out[i] += value[node]
    return out


def apply(response: MeasurementResponse, model: dict) -> MeasurementResponse:
    """Correct width, depth and height of RGB videos; other videos are left alone."""
    videos = []
    for clip in response.videos:
        if calibration.KINDS[clip.pose_source] != KIND or clip.scale.status == "reference_scaled":
            videos.append(clip)
            continue
        objects = []
        for track in clip.objects:
            estimates = {a: d for a in AXES if (d := track.dimensions.get(a)) is not None}
            if not estimates:
                objects.append(track)
                continue
            raw = {a: d.cm for a, d in estimates.items()}
            label = canonical_label(track.label)
            rows = [_features(raw, a, label, d.method, d.views or 0, model["labels"],
                              model["methods"]) for a, d in estimates.items()]
            logs = predict(model, rows)
            dimensions = dict(track.dimensions)
            for (axis, estimate), value in zip(estimates.items(), logs):
                dimensions[axis] = estimate.model_copy(
                    update={"cm": round(estimate.cm * math.exp(value), 2)})
            qualifiers = sorted(set(track.qualifiers) | {QUALIFIER, calibration.QUALIFIER})
            objects.append(track.model_copy(
                update={"dimensions": dimensions, "qualifiers": qualifiers}))
        videos.append(clip.model_copy(update={"objects": objects}))
    return MeasurementResponse(videos=videos)


# ---------------------------------------------------------------- training (scikit-learn)

PARAMS = {"max_iter": 300, "learning_rate": 0.05, "max_depth": 3, "min_samples_leaf": 20,
          "l2_regularization": 1.0, "random_state": 0}


def load_rows(folder: Path, rooms: dict[str, str]) -> list[dict]:
    """RGB dimension rows of one evaluation folder (``truth.json`` + ``dav2.json``)."""
    truth = json.loads((folder / "truth.json").read_text())
    response = MeasurementResponse.model_validate_json((folder / "dav2.json").read_text())
    tracks = {}
    for clip in response.videos:
        if calibration.KINDS[clip.pose_source] != KIND:
            continue
        for track in clip.objects:
            tracks[(clip.video_id, track.track_id)] = track
    rows = []
    for row in size_prior.labelled_samples(response, truth):
        if row["kind"] != KIND:
            continue
        track = tracks[(row["video_id"], row["track_id"])]
        raw = {a: d.cm for a in AXES if (d := track.dimensions.get(a)) is not None}
        rows.append(dict(row, raw=raw, label=canonical_label(row["label"]),
                         views=track.dimensions[row["axis"]].views or 0,
                         room=calibration.room_of(row["video_id"], rooms), source=folder.name))
    return rows


def _matrix(rows, labels, methods):
    return np.array([_features(r["raw"], r["axis"], r["label"], r["method"], r["views"],
                               labels, methods) for r in rows], float)


def _export(regressor, labels, methods) -> dict:
    trees = []
    for (predictor,) in regressor._predictors:
        nodes = predictor.nodes
        trees.append({
            "feature": nodes["feature_idx"].astype(int).tolist(),
            "threshold": nodes["num_threshold"].astype(float).tolist(),
            "left": nodes["left"].astype(int).tolist(),
            "right": nodes["right"].astype(int).tolist(),
            "missing_left": nodes["missing_go_to_left"].astype(bool).tolist(),
            "leaf": nodes["is_leaf"].astype(bool).tolist(),
            "value": nodes["value"].astype(float).tolist(),
        })
    return {"format": FORMAT, "kind": KIND, "labels": labels, "methods": methods,
            "baseline": float(np.ravel(regressor._baseline_prediction)[0]), "trees": trees}


def _fit_trees(rows: list[dict]) -> dict:
    from sklearn.ensemble import HistGradientBoostingRegressor

    labels = sorted({r["label"] for r in rows})
    methods = sorted({r["method"] for r in rows})
    regressor = HistGradientBoostingRegressor(**PARAMS)
    regressor.fit(_matrix(rows, labels, methods),
                  np.array([math.log(r["actual"] / r["estimate"]) for r in rows]))
    return _export(regressor, labels, methods)


def _corrected(model: dict, rows: list[dict]) -> list[dict]:
    logs = predict(model, _matrix(rows, model["labels"], model["methods"]))
    return [dict(r, calibrated=r["estimate"] * math.exp(v),
                 residual=math.log(r["actual"] / (r["estimate"] * math.exp(v))))
            for r, v in zip(rows, logs)]


def _out_of_fold(rows: list[dict], folds: int = 5) -> list[dict]:
    """Corrected rows, each predicted by trees that did not see its room."""
    rooms = sorted({r["room"] for r in rows})
    fold = {room: i % folds for i, room in enumerate(rooms)}
    out = []
    for k in range(folds):
        train = [r for r in rows if fold[r["room"]] != k]
        test = [r for r in rows if fold[r["room"]] == k]
        if test:
            out += _corrected(_fit_trees(train), test)
    return out


def fit(rows: list[dict]) -> dict:
    """Trees on all rows, plus the size-prior error model of out-of-fold corrections."""
    model = _fit_trees(rows)
    model["errors"] = size_prior.error_model(_out_of_fold(rows))
    model["samples"] = len(rows)
    model["rooms"] = len({r["room"] for r in rows})
    return model


def cross_validate(rows: list[dict], evaluate: str, prior: dict, objects: list[dict],
                   rooms: dict[str, str]) -> dict:
    """Leave-one-room-out MAE on the ``evaluate`` folder, the deployed way vs the current one.

    Each held-out room's corrections come from a model fitted without that room (including
    its out-of-fold error model); size distributions also leave the room out.
    """
    held_rows = [r for r in rows if r["source"] == evaluate]
    errors = {"calibration": [], "learned": []}
    for held in sorted({r["room"] for r in held_rows}):
        test = [r for r in held_rows if r["room"] == held]
        train = [r for r in rows if r["room"] != held]
        sizes = size_prior.size_distributions(
            [o for o in objects if rooms.get(o["scan"], f"scan-{o['scan']}") != held])
        factors = calibration.fit(train)
        current = size_prior._residuals(test, factors)
        current_errors = size_prior.error_model(size_prior._residuals(train, factors))[KIND]
        model = fit(train)
        learned = _corrected(model, test)
        for name, items, errs in (("calibration", current, current_errors),
                                  ("learned", learned, model["errors"][KIND])):
            by = defaultdict(list)
            for r in items:
                by[(r["video_id"], r["track_id"], r["label"])].append(r)
            for (_, _, label), group in by.items():
                measured = {r["axis"]: r["calibrated"] for r in group}
                final = (size_prior.posterior(measured, sizes[label], errs)
                         if label in sizes else measured)
                errors[name] += [abs(final[r["axis"]] - r["actual"]) for r in group]
    report = {}
    for name, values in errors.items():
        values = np.array(values)
        report[name] = {"mae_cm": round(float(values.mean()), 2),
                        "within_5cm": round(float(np.mean(values <= 5)), 3),
                        "within_10cm": round(float(np.mean(values <= 10)), 3),
                        "samples": len(values)}
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    fit_cmd = sub.add_parser("fit")
    fit_cmd.add_argument("--set", type=Path, action="append", required=True,
                         help="folder with truth.json and dav2.json (repeatable)")
    fit_cmd.add_argument("--metadata", type=Path, required=True)
    fit_cmd.add_argument("--evaluate", type=Path, help="also cross-validate on this --set")
    fit_cmd.add_argument("--size-prior", type=Path)
    fit_cmd.add_argument("--objects", type=Path, help="ARKitScenes object sizes CSV")
    fit_cmd.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    rooms = calibration.rooms_from_metadata(args.metadata)
    rows = [row for folder in args.set for row in load_rows(folder, rooms)]
    if args.evaluate:
        prior = json.loads(args.size_prior.read_text())
        with args.objects.open(newline="") as handle:
            objects = [dict(r, width=float(r["width_cm"]), depth=float(r["depth_cm"]),
                            height=float(r["height_cm"])) for r in csv.DictReader(handle)]
        print(json.dumps(cross_validate(rows, args.evaluate.name, prior, objects, rooms),
                         indent=2))
    model = fit(rows)
    args.output.write_text(json.dumps(model, separators=(",", ":")))
    print(json.dumps({"samples": model["samples"], "rooms": model["rooms"],
                      "trees": len(model["trees"]), "output": str(args.output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
