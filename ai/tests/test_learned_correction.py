import math

import numpy as np
import pytest

from ai.measurement import learned_correction
from ai.measurement.moving_contract import MeasurementResponse, VideoResult


def stump(feature, threshold, low, high):
    return {"feature": [feature, 0, 0], "threshold": [threshold, 0, 0], "left": [1, 0, 0],
            "right": [2, 0, 0], "missing_left": [True, False, False],
            "leaf": [False, True, True], "value": [0.0, low, high]}


# Feature 0 is log(own estimate): halve estimates above 100 cm (log 100 = 4.6), keep others.
MODEL = {"format": learned_correction.FORMAT, "kind": "rgb", "labels": ["sofa"],
         "methods": ["registered_multiview"], "baseline": 0.0,
         "trees": [stump(0, math.log(100), 0.0, math.log(0.5))], "errors": {}}


def clip(pose_source="rgb_metric_depth_pnp", width=180.0, scale="model_metric_scale"):
    dim = {"cm": width, "method": "registered_multiview", "scale_source": "pretrained_depth",
           "views": 3}
    return VideoResult.model_validate({
        "video_id": "v", "device": "cpu", "depth_model_family": "depth-anything-v2",
        "pose_source": pose_source, "intrinsics_source": "approximate_phone_fov",
        "scale": {"status": scale}, "poses": [],
        "depth_timing": {"frames": 1, "total_s": 0.1, "median_s": 0.1},
        "objects": [{"track_id": "t", "label": "sofa", "status": "estimated",
                     "dimensions": {"width": dim, "depth": dict(dim, cm=80.0), "height": None},
                     "frames": [1], "qualifiers": []}],
    })


def test_trees_correct_rgb_dimensions():
    out = learned_correction.apply(MeasurementResponse(videos=[clip()]), MODEL)
    track = out.videos[0].objects[0]
    assert track.dimensions["width"].cm == pytest.approx(90.0)
    assert track.dimensions["depth"].cm == pytest.approx(80.0)
    assert learned_correction.QUALIFIER in track.qualifiers


def test_arkit_and_reference_scaled_videos_are_left_alone():
    for video in (clip(pose_source="capture_poses"), clip(scale="reference_scaled")):
        response = MeasurementResponse(videos=[video])
        assert learned_correction.apply(response, MODEL) == response


def test_missing_feature_follows_the_missing_branch():
    tree = stump(2, math.log(50), 1.0, 2.0)  # feature 2: log depth; NaN goes left
    model = dict(MODEL, trees=[tree])
    assert learned_correction.predict(model, np.array([[0, 0, math.nan]])) == [1.0]
    assert learned_correction.predict(model, np.array([[0, 0, math.log(80)]])) == [2.0]


def test_shipped_model_loads_and_predicts():
    from ai.service.pipeline import load_learned

    model = load_learned("depth-anything-v2")
    assert model["format"] == learned_correction.FORMAT and len(model["trees"]) > 10
    assert set(model["errors"]["rgb"]) >= {"tau2", "sigma2"}
    out = learned_correction.apply(MeasurementResponse(videos=[clip()]), model)
    corrected = out.videos[0].objects[0].dimensions["width"].cm
    assert 60 < corrected < 180  # raw RGB video overestimates; the trees shrink it
