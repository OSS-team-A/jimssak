"""Learning curve of the learned size correction: mean error by number of trees.

Fits the same gradient-boosted trees as ``ai.measurement.learned_correction`` (same features
and ``PARAMS``) with whole rooms split into 5 folds, and records the mean absolute error in cm
after each added tree, both on the rooms used for fitting and on the held-out rooms.
The size prior is not applied, so the end point is a little above the final 10.78 cm.

    PYTHONPATH=. python experiments/size-estimation/learning_curve.py \
        --set outputs/dev-eval-200 --set outputs/train-eval-400 \
        --metadata outputs/arkit-depth-fix/metadata.csv \
        --output experiments/size-estimation/results/learning-curve.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from ai.measurement import calibration
from ai.measurement.learned_correction import PARAMS, _matrix, load_rows

FOLDS = 5
REPORTED = [1, 5, 10, 20, 50, 100, 150, 200, 250, 300]


def curve(rows: list[dict]) -> dict:
    labels = sorted({r["label"] for r in rows})
    methods = sorted({r["method"] for r in rows})
    features = _matrix(rows, labels, methods)
    estimate = np.array([r["estimate"] for r in rows])
    actual = np.array([r["actual"] for r in rows])
    target = np.log(actual / estimate)
    rooms = sorted({r["room"] for r in rows})
    fold_of = {room: i % FOLDS for i, room in enumerate(rooms)}
    fold = np.array([fold_of[r["room"]] for r in rows])

    trees = PARAMS["max_iter"]
    train = np.zeros(trees)
    held_out = np.zeros((trees, len(rows)))
    for k in range(FOLDS):
        fit_rows = fold != k
        model = HistGradientBoostingRegressor(**PARAMS).fit(features[fit_rows], target[fit_rows])
        stages = zip(model.staged_predict(features[fit_rows]),
                     model.staged_predict(features[~fit_rows]))
        for i, (on_fit, on_held) in enumerate(stages):
            train[i] += np.mean(np.abs(estimate[fit_rows] * np.exp(on_fit)
                                       - actual[fit_rows])) / FOLDS
            held_out[i, ~fit_rows] = np.abs(estimate[~fit_rows] * np.exp(on_held)
                                            - actual[~fit_rows])
    valid = held_out.mean(axis=1)
    return {"dimensions": len(rows), "rooms": len(rooms), "folds": FOLDS, "params": PARAMS,
            "raw_mae_cm": round(float(np.mean(np.abs(estimate - actual))), 2),
            "best_trees": int(valid.argmin()) + 1,
            "summary": [{"trees": n, "train_mae_cm": round(float(train[n - 1]), 2),
                         "held_out_mae_cm": round(float(valid[n - 1]), 2)} for n in REPORTED],
            "train_mae_cm": [round(float(v), 4) for v in train],
            "held_out_mae_cm": [round(float(v), 4) for v in valid]}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--set", type=Path, action="append", required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    rooms = calibration.rooms_from_metadata(args.metadata)
    rows = [row for folder in args.set for row in load_rows(folder, rooms)]
    report = curve(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=1) + "\n")
    print(f"dimensions {report['dimensions']}, rooms {report['rooms']}, "
          f"raw {report['raw_mae_cm']} cm, best {report['best_trees']} trees")
    for s in report["summary"]:
        print(f"{s['trees']:>4} trees  train {s['train_mae_cm']:>6}  "
              f"held-out {s['held_out_mae_cm']:>6}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
