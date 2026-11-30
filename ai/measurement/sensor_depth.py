"""Read iPhone LiDAR depth maps recorded next to an ARKit capture.

The recorder (``capture/ios``) writes one raw little-endian file per recorded frame: ARKit's
``smoothedSceneDepth`` in meters, row-major in the native sensor orientation of the video, plus
an optional ``uint8`` ARKit confidence map of the same size (0 low, 1 medium, 2 high).
"""

from pathlib import Path

import cv2
import numpy as np

from ai.measurement.moving_contract import SensorDepthFrame

# ``VideoResult.depth_model_family`` of a video measured with LiDAR depth instead of a model.
LIDAR_FAMILY = "arkit-lidar"
DTYPES = {"float16le": "<f2", "float32le": "<f4"}


def _resolve(path: Path, base: Path | None) -> Path:
    return path if path.is_absolute() or base is None else base / path


def load(
    frame: SensorDepthFrame, turns: int, size: tuple[int, int], base: Path | None = None,
) -> np.ndarray:
    """Depth in meters, rotated like the video frame and resized to ``size`` (width, height).

    Missing and low-confidence pixels are 0, the value the measurement code already skips.
    Nearest-neighbour resizing keeps object edges from blending into the background.
    """
    width, height = frame.size_px
    raw = np.fromfile(_resolve(frame.path, base), dtype=DTYPES[frame.format])
    if raw.size != width * height:
        raise ValueError(
            f"Sensor depth for frame {frame.frame_index} has {raw.size} values, "
            f"expected {width}x{height}"
        )
    depth = raw.reshape(height, width).astype(np.float32)
    depth[~np.isfinite(depth) | (depth <= 0)] = 0
    if frame.confidence_path is not None:
        confidence = np.fromfile(_resolve(frame.confidence_path, base), dtype=np.uint8)
        if confidence.size != width * height:
            raise ValueError(f"Confidence map for frame {frame.frame_index} has the wrong size")
        depth[confidence.reshape(height, width) < frame.min_confidence] = 0
    depth = np.ascontiguousarray(np.rot90(depth, turns))
    return cv2.resize(depth, tuple(size), interpolation=cv2.INTER_NEAREST)


def write(path: Path, depth_m: np.ndarray, fmt: str = "float16le") -> None:
    """Write a depth map in the recorder's raw format (used to replay ARKitScenes scans)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    values = np.nan_to_num(np.asarray(depth_m, dtype=np.float32), nan=0.0, posinf=0.0)
    values[values < 0] = 0
    values.astype(DTYPES[fmt]).tofile(path)
