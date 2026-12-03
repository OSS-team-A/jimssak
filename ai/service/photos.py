"""Item photos: which frames to show for an item, and the region and outline to draw.

The backend captures the photos from the stored video (``backend/app/services/snapshots.py``);
the analyzer only says where to look. For each photo it sends the frame time, a crop box around
the item (with some room around it so the user sees where it stands) and the item's outline,
all in the pixels of the recognition (``annotation_size_px``, given as ``frame_size`` so the
backend can scale them to the real frame).
"""

from __future__ import annotations

from collections import defaultdict

MAX_PHOTOS = 3
# Room around the item, as a share of its box size on each side.
MARGIN = 0.35
# The crop is at least this share of the frame's shorter side, so small items keep context.
MIN_CROP = 0.45
# Outline points sent per photo (the polygon is thinned to this many).
MAX_POINTS = 64
# A box touching the frame edge (within this many pixels) is probably cut off.
EDGE_PX = 4


def views_by_track(views) -> dict[str, dict[int, object]]:
    """``{track_id: {frame_index: view}}`` from the recognition's views."""
    out: dict[str, dict[int, object]] = defaultdict(dict)
    for view in views:
        out[view.track_id][view.frame_index] = view
    return out


def _box(view) -> tuple[float, float, float, float] | None:
    if view.bbox is not None:
        b = view.bbox
        return b.x1, b.y1, b.x2, b.y2
    if view.mask_polygon_px:
        xs = [p[0] for p in view.mask_polygon_px]
        ys = [p[1] for p in view.mask_polygon_px]
        return min(xs), min(ys), max(xs), max(ys)
    return None


def _score(box, size) -> float:
    """Bigger is better; boxes cut off by the frame edge count for less."""
    w, h = size
    x1, y1, x2, y2 = box
    area = (x2 - x1) * (y2 - y1) / float(w * h)
    edges = sum((x1 <= EDGE_PX, y1 <= EDGE_PX, x2 >= w - EDGE_PX, y2 >= h - EDGE_PX))
    return area * (0.5 ** edges)


def pick_frames(frames: dict[int, object], size, count: int = MAX_PHOTOS) -> list[int]:
    """The frame where the item is shown best, then others spread over its time on screen."""
    scored = [(f, _score(b, size)) for f, v in frames.items() if (b := _box(v)) is not None]
    if not scored:
        return []
    scored.sort(key=lambda t: t[0])
    best = max(scored, key=lambda t: t[1])[0]
    chosen = [best]
    if len(scored) > 1 and count > 1:
        # Split the time on screen into count-1 parts and take the best frame of each part
        # that is not right next to a chosen one.
        rest = [t for t in scored if t[0] != best]
        parts = count - 1
        for k in range(parts):
            part = rest[k * len(rest) // parts:(k + 1) * len(rest) // parts]
            part = [t for t in part if all(abs(t[0] - c) > 15 for c in chosen)]
            if part:
                chosen.append(max(part, key=lambda t: t[1])[0])
    return sorted(chosen)[:count]


def _thin(points, limit: int = MAX_POINTS) -> list[list[int]]:
    if len(points) <= limit:
        keep = points
    else:
        step = len(points) / limit
        keep = [points[int(i * step)] for i in range(limit)]
    return [[max(0, round(x)), max(0, round(y))] for x, y in keep]


def crop_box(box, size) -> list[int]:
    """A crop around ``box`` with room on each side, kept inside the frame."""
    w, h = size
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    side = MIN_CROP * min(w, h)
    cw, ch = max(bw * (1 + 2 * MARGIN), side), max(bh * (1 + 2 * MARGIN), side)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    left = min(max(0.0, cx - cw / 2), max(0.0, w - cw))
    top = min(max(0.0, cy - ch / 2), max(0.0, h - ch))
    right, bottom = min(w, left + cw), min(h, top + ch)
    return [int(left), int(top), max(int(left) + 1, int(right)), max(int(top) + 1, int(bottom))]


def snapshot(view, size, fps: float) -> dict:
    """One photo request for the backend: time, crop and outline of the item in ``view``."""
    box = _box(view)
    shot = {"time_ms": round(view.frame_index / fps * 1000), "image_url": None,
            "frame_index": view.frame_index, "frame_size": [int(size[0]), int(size[1])]}
    if box is not None:
        shot["bbox"] = crop_box(box, size)
        if view.mask_polygon_px:
            shot["outline"] = _thin(list(view.mask_polygon_px))
        else:
            x1, y1, x2, y2 = box
            shot["outline"] = _thin([(x1, y1), (x2, y1), (x2, y2), (x1, y2)])
    return shot


def snapshots(frames: dict[int, object], size, fps: float | None,
              count: int = MAX_PHOTOS) -> list[dict]:
    if not fps or not frames:
        return []
    return [snapshot(frames[f], size, fps) for f in pick_frames(frames, size, count)]
