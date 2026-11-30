import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")

from ai.measurement.depth_geometry import table_dimensions  # noqa: E402
from ai.measurement.moving_camera import CameraTracker, relative_pose  # noqa: E402
from ai.measurement.moving_contract import ObjectView, VideoInput  # noqa: E402
from ai.measurement.moving_video import _calibrate  # noqa: E402


def projection(points, camera):
    projected = points @ camera.T
    return projected[:, :2] / projected[:, 2:]


@pytest.mark.parametrize("vary_intrinsics", (False, True))
def test_translation_and_rotation_only_are_distinguished(vary_intrinsics):
    rng = np.random.default_rng(553)
    points = rng.uniform([-1, -0.7, 2.0], [1, 0.7, 4.0], size=(80, 3))
    camera = np.array([[440., 0, 320], [0, 440., 240], [0, 0, 1]])
    rotation = cv2.Rodrigues(np.array([0.03, -0.08, 0.01]))[0]
    source = projection(points, camera)
    target_k = camera.copy()
    if vary_intrinsics:
        target_k[0, 0] *= 1.07
        target_k[1, 1] *= 1.05
        target_k[0, 2] += 7
    for movement in [np.array([0.30, 0, 0.05]), np.zeros(3)]:
        target = projection(points @ rotation.T + movement, target_k)
        result = relative_pose(source, target, points[:, 2], camera, target_k)
        assert result is not None
        assert result[0] == pytest.approx(rotation, abs=1e-5)
        assert result[1] == pytest.approx(movement, abs=1e-5)
        assert (result[4] > 1) == bool(np.linalg.norm(movement))


def test_tabletop_and_floor_are_distinct_metric_planes():
    camera = np.array([[320., 0, 240], [0, 320., 170], [0, 0, 1]])
    tabletop = np.array([[-.5, .9, 2.5], [.5, .9, 2.5], [.5, .9, 2], [-.5, .9, 2]])
    floor = np.array([[-.3, 1.6, 2.2], [.3, 1.6, 2.3]])
    row = np.arange(450, dtype=float)[:, None]
    depth = np.broadcast_to(.9 * 320 / np.maximum(1, row - 170), (450, 480)).copy()
    for x, y in np.rint(projection(floor, camera)).astype(int):
        depth[y - 2:y + 3, x - 2:x + 3] = 1.6 * 320 / (row[y - 2:y + 3] - 170)
    observation = ObjectView(
        frame_index=0, track_id="desk", label="desk",
        tabletop_px=projection(tabletop, camera).tolist(),
        floor_contacts_px=projection(floor, camera).tolist(),
    )
    estimates, _ = table_dimensions(observation, depth, camera, np.array([0., -1., 0.]))
    assert estimates == pytest.approx({"top_width": 100., "top_depth": 50., "height": 70.}, abs=1)


def test_scale_only_uses_the_explicit_dimension():
    view = {"frame_index": 0, "track_id": "desk", "label": "desk",
            "bbox": {"x1": 1, "y1": 1, "x2": 10, "y2": 10}}
    clip = VideoInput(
        video_id="clip", path="video.mp4", annotation_size_px=(640, 480), views=[view],
        scale_reference={"track_id": "desk", "dimension": "top_width", "cm": 59},
    )
    results = [{"track_id": "desk", "dimensions": {
        "top_width": {"cm": 118}, "top_depth": {"cm": 72}, "overall_width": None,
    }}]
    assert _calibrate(clip, results)["factor"] == 0.5
    assert results[0]["dimensions"] == {
        "top_width": {"cm": 59, "scale_source": "reference_dimension"},
        "top_depth": {"cm": 36, "scale_source": "reference_dimension"}, "overall_width": None,
    }


def test_video_emits_typed_result_from_mock_box_and_capture_pose(monkeypatch):
    from ai.measurement import moving_video

    class MockDepth:
        device = "cpu"

        def __call__(self, image, turns):
            return np.full(image.shape[:2], 2.0)

    image = np.zeros((100, 100, 3), dtype=np.uint8)
    clip = VideoInput(
        video_id="mock-move", path="mock.avi", annotation_size_px=(100, 100),
        intrinsics={"fx": 100, "fy": 100, "cx": 50, "cy": 50},
        capture_poses=[{
            "frame_index": 5,
            "world_to_camera_rotation": np.eye(3).tolist(),
            "world_to_camera_translation_m": [0, 0, 0],
        }],
        views=[{
            "frame_index": 5, "track_id": "desk", "label": "desk",
            "bbox": {"x1": 25, "x2": 75, "y1": 25, "y2": 75},
            "camera_up": [0, -1, 0],
        }],
    )
    monkeypatch.setattr(moving_video, "_video_frames", lambda *args: [(5, image)])
    result = moving_video.estimate_video(clip, MockDepth())
    assert result.pose_source == "capture_poses"
    assert result.poses[0].frame_index == 5
    assert result.objects[0].dimensions["depth"] is None
    assert result.objects[0].dimensions["width"].scale_source == "pretrained_depth"
    assert "bounding_box_is_approximate" in result.objects[0].qualifiers


@pytest.mark.parametrize("override", [None, "zoedepth"])
def test_job_routes_each_video_and_reuses_loaded_models(monkeypatch, tmp_path, override):
    from ai.measurement import moving_video

    loaded = []

    class MockDepth:
        device = "cpu"

        def __init__(self, family, *, device):
            self.family = family
            self.torch = self
            loaded.append(family)

        def set_num_threads(self, count):
            pass

        def __call__(self, image, turns):
            return np.full(image.shape[:2], 2.0)

    monkeypatch.setattr(moving_video, "MetricDepth", MockDepth)
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    monkeypatch.setattr(moving_video, "_video_frames", lambda *args: [(0, image)])
    (tmp_path / "clip.avi").write_bytes(b"mock video bytes")
    clip = {
        "path": "clip.avi", "annotation_size_px": [100, 100],
        "views": [{"frame_index": 0, "track_id": "box", "label": "box",
                   "bbox": {"x1": 20, "y1": 20, "x2": 70, "y2": 70}, "camera_up": [0, -1, 0]}],
    }
    capture = {
        "intrinsics": {"fx": 100, "fy": 100, "cx": 50, "cy": 50},
        "capture_poses": [{
            "frame_index": 0, "world_to_camera_rotation": np.eye(3).tolist(),
            "world_to_camera_translation_m": [0, 0, 0],
        }],
    }
    job = moving_video.MeasurementJob.model_validate({"videos": [
        dict(clip, video_id="first"),
        dict(clip | capture, video_id="arkit"),
        dict(clip, video_id="last"),
    ]})
    result = moving_video.estimate_job(
        job, model_override=override, device="cpu", base_directory=tmp_path
    )
    assert [v.video_id for v in result.videos] == ["first", "arkit", "last"]
    expected = [override] * 3 if override else ["depth-pro", "depth-anything-v2", "depth-pro"]
    assert [v.depth_model_family for v in result.videos] == expected
    assert loaded == list(dict.fromkeys(expected))
    assert len({v.source_sha256 for v in result.videos}) == 1
    assert not job.videos[0].path.is_absolute()


def _render_two_planes(offset_x, texture, focal=300.0, size=(320, 240)):
    """Image and depth of a textured step (Z=2 m left, Z=3 m right) from x = offset_x."""
    width, height = size
    u, v = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    cx, cy = width / 2, height / 2
    near_x = (u - cx) * 2.0 / focal + offset_x
    far_x = (u - cx) * 3.0 / focal + offset_x
    use_near = near_x < 0
    depth = np.where(use_near, 2.0, 3.0).astype(np.float32)
    world_x = np.where(use_near, near_x, far_x)
    world_y = (v - cy) * depth / focal
    scale = texture[0].shape[1] / 6.0  # texture covers x, y in [-3, 3] m
    map_x = ((world_x + 3.0) * scale).astype(np.float32)
    map_y = ((world_y + 3.0) * scale).astype(np.float32)
    plane = np.where(use_near, 0, 1).astype(np.uint8)
    image = np.empty((height, width, 3), np.uint8)
    for index in (0, 1):
        warped = cv2.remap(texture[index], map_x, map_y, cv2.INTER_LINEAR)
        image[plane == index] = warped[plane == index]
    camera = np.array([[focal, 0, cx], [0, focal, cy], [0, 0, 1]])
    return image, depth, camera


@pytest.mark.parametrize("history, components", [(3, 2), (6, 1)])
def test_longer_history_bridges_unmatched_frames(history, components):
    rng = np.random.default_rng(4)
    texture = [cv2.GaussianBlur(rng.integers(0, 255, (1200, 1200, 3), dtype=np.uint8),
                                (0, 0), 1.2) for _ in range(2)]
    tracker = CameraTracker(None, history=history)
    poses = []
    for index, offset in enumerate([0.0, 0.04, 0.08, 0.12, 0.16, 0.20, 0.24]):
        image, depth, camera = _render_two_planes(offset, texture)
        if index in (2, 3, 4):
            image = np.zeros_like(image)  # frames that match nothing, e.g. motion blur
        poses.append(tracker.add(index, image, depth, camera))
    textured = [poses[i] for i in (0, 1, 5, 6)]
    assert len({pose.component for pose in textured}) == components
    if components == 1:
        moved = poses[5].center - poses[0].center
        assert np.allclose(moved, [0.20, 0, 0], atol=0.02)


def test_frame_hiding_the_floor_borrows_it_from_the_same_camera_path(monkeypatch):
    from ai.measurement import moving_video

    size, f, camera_height = 100, 100.0, 1.0
    rows = np.arange(size, dtype=float)[:, None] - 50

    def floor_depth():
        # Camera 1 m above a level floor, looking straight ahead: rows below the
        # horizon see the floor at depth h * f / (row - cy).
        depth = np.full((size, size), 4.0)
        below = rows[:, 0] > 2
        depth[below] = np.minimum(camera_height * f / rows[below], 4.0)
        return depth

    class MockDepth:
        device = "cpu"

        def __call__(self, image, turns):
            if image[0, 0, 0] == 1:  # close-up: a box fills the lower frame
                return np.full((size, size), 1.5)
            return floor_depth()

    wide = np.zeros((size, size, 3), dtype=np.uint8)
    close = np.ones((size, size, 3), dtype=np.uint8)
    pose = {"world_to_camera_rotation": np.eye(3).tolist(),
            "world_to_camera_translation_m": [0, 0, 0]}
    box = {"x1": 10, "x2": 90, "y1": 10, "y2": 99}
    clip = VideoInput(
        video_id="close-up", path="mock.avi", annotation_size_px=(size, size),
        intrinsics={"fx": f, "fy": f, "cx": 50, "cy": 50},
        capture_poses=[{"frame_index": 0, **pose}, {"frame_index": 5, **pose}],
        views=[
            {"frame_index": 0, "track_id": "lamp", "label": "lamp",
             "mask_polygon_px": [[45, 10], [55, 10], [55, 30], [45, 30]]},
            {"frame_index": 5, "track_id": "box", "label": "cabinet",
             "mask_polygon_px": [[box["x1"], box["y1"]], [box["x2"], box["y1"]],
                                 [box["x2"], box["y2"]], [box["x1"], box["y2"]]]},
        ],
    )
    monkeypatch.setattr(moving_video, "_video_frames", lambda *args: [(0, wide), (5, close)])
    result = moving_video.estimate_video(clip, MockDepth())
    cabinet = next(o for o in result.objects if o.track_id == "box")
    assert cabinet.status != "unavailable"
    assert cabinet.dimensions["height"].cm == pytest.approx(150 * 89 / 100, rel=0.1)
    assert "floor_from_other_frames" in cabinet.qualifiers


def _flat_object_view(x1, y1, x2, y2, complete, size=(480, 640)):
    from ai.measurement.depth_geometry import object_dimensions
    from ai.measurement.moving_video import _shape_mask

    camera = np.array([[300., 0, 320], [0, 300., 240], [0, 0, 1]])
    depth = np.full(size, 2.0)
    view = ObjectView(frame_index=0, track_id="shelf", label="bookshelf", complete=complete,
                      mask_polygon_px=[[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
    return object_dimensions(view, _shape_mask(view, size), depth, camera,
                             np.array([0., -1., 0.]))


def test_view_cut_at_a_side_keeps_only_its_height():
    whole = _flat_object_view(100, 100, 300, 400, complete=True)
    side_cut = _flat_object_view(450, 100, 639, 400, complete=False)
    assert set(whole) == {"width", "depth", "height"}
    assert side_cut.keys() == {"height"}
    assert side_cut["height"] == pytest.approx(whole["height"], rel=0.02)
    # Cut at the top or bottom, or marked incomplete without reaching a border (hidden
    # behind something): nothing from this view.
    assert _flat_object_view(100, 0, 300, 300, complete=False) == {}
    assert _flat_object_view(100, 100, 300, 400, complete=False) == {}


def test_lidar_video_uses_sensor_depth_and_loads_no_model(monkeypatch, tmp_path):
    from ai.measurement import moving_video, sensor_depth

    class ModelDepth:
        device = "cpu"
        family = "depth-anything-v2"

        def __call__(self, image, turns):
            return np.full(image.shape[:2], 2.0)

    def no_model(*args, **kwargs):
        raise AssertionError("a LiDAR video must not load a depth model")

    image = np.zeros((100, 100, 3), dtype=np.uint8)
    sensor_depth.write(tmp_path / "depth" / "000005.f16", np.full((25, 25), 2.0))
    clip = {
        "path": "clip.avi", "annotation_size_px": [100, 100],
        "intrinsics": {"fx": 100, "fy": 100, "cx": 50, "cy": 50},
        "capture_poses": [{
            "frame_index": 5, "world_to_camera_rotation": np.eye(3).tolist(),
            "world_to_camera_translation_m": [0, 0, 0],
        }],
        "views": [{"frame_index": 5, "track_id": "desk", "label": "desk",
                   "bbox": {"x1": 25, "x2": 75, "y1": 25, "y2": 75}, "camera_up": [0, -1, 0]}],
    }
    lidar = dict(clip, video_id="lidar", sensor_depth=[
        {"frame_index": 5, "path": "depth/000005.f16", "size_px": [25, 25]}])
    monkeypatch.setattr(moving_video, "_video_frames", lambda *args: [(5, image)])
    (tmp_path / "clip.avi").write_bytes(b"mock video bytes")
    expected = moving_video.estimate_video(VideoInput(**dict(clip, video_id="model")),
                                           ModelDepth())
    monkeypatch.setattr(moving_video, "MetricDepth", no_model)
    job = moving_video.MeasurementJob.model_validate({"videos": [lidar]})
    (result,) = moving_video.estimate_job(job, base_directory=tmp_path).videos
    assert result.depth_model_family == sensor_depth.LIDAR_FAMILY
    width = result.objects[0].dimensions["width"]
    assert width.scale_source == "sensor_depth"
    assert width.cm == pytest.approx(expected.objects[0].dimensions["width"].cm, rel=1e-3)


def test_sensor_depth_must_cover_views_and_needs_capture_poses():
    base = {
        "video_id": "lidar", "path": "clip.avi", "annotation_size_px": [100, 100],
        "intrinsics": {"fx": 100, "fy": 100, "cx": 50, "cy": 50},
        "views": [{"frame_index": 5, "track_id": "desk", "label": "desk",
                   "bbox": {"x1": 25, "x2": 75, "y1": 25, "y2": 75}}],
        "sensor_depth": [{"frame_index": 4, "path": "d.f16", "size_px": [25, 25]}],
    }
    with pytest.raises(ValueError, match="capture poses"):
        VideoInput(**base)
    poses = [{"frame_index": 5, "world_to_camera_rotation": np.eye(3).tolist(),
              "world_to_camera_translation_m": [0, 0, 0]}]
    with pytest.raises(ValueError, match="cover every object"):
        VideoInput(**base, capture_poses=poses)
    wide = [{"frame_index": 5, "path": "d.f16", "size_px": [32, 24]}]
    with pytest.raises(ValueError, match="aspect ratio"):
        VideoInput(**(base | {"sensor_depth": wide}), capture_poses=poses)
