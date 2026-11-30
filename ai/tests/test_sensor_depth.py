import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("cv2")

from ai.measurement import sensor_depth  # noqa: E402
from ai.measurement.moving_contract import SensorDepthFrame  # noqa: E402


@pytest.mark.parametrize("turns", range(4))
def test_load_rotates_like_the_video_and_resizes(tmp_path, turns):
    depth = np.arange(12, dtype=np.float32).reshape(3, 4) + 1  # native 4x3
    sensor_depth.write(tmp_path / "d.f16", depth)
    frame = SensorDepthFrame(frame_index=0, path="d.f16", size_px=(4, 3))
    size = (6, 8) if turns % 2 else (8, 6)
    loaded = sensor_depth.load(frame, turns, size, base=tmp_path)
    assert loaded.shape == size[::-1]
    expected = np.rot90(depth, turns)
    assert np.allclose(loaded[::2, ::2], expected)


def test_low_confidence_and_invalid_values_become_missing(tmp_path):
    depth = np.array([[1.0, 2.0], [np.nan, -1.0]], np.float32)
    sensor_depth.write(tmp_path / "d.f32", depth, "float32le")
    np.array([[2, 0], [2, 2]], np.uint8).tofile(tmp_path / "c.u8")
    frame = SensorDepthFrame(frame_index=3, path=tmp_path / "d.f32", size_px=(2, 2),
                             format="float32le", confidence_path=tmp_path / "c.u8")
    assert sensor_depth.load(frame, 0, (2, 2)).tolist() == [[1.0, 0.0], [0.0, 0.0]]
    with pytest.raises(ValueError, match="expected 3x2"):
        sensor_depth.load(frame.model_copy(update={"size_px": (3, 2)}), 0, (3, 2))
