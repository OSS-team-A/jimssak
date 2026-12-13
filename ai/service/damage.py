"""Damage check for items found again after the move.

For each item that the comparison paired (``ai.service.comparison``), the same photos the user
sees are cut out of both videos, tightly around the item, and AI 1's wood-damage detector
(hole, blister, crack, scratch; ``ai/training/ai1/predict_damage.py``) looks at them. Damage
of a kind that is seen after the move but on none of the before-move photos makes the item
``changed``; the user is asked to look at the photos, as for a missing item.

The detector runs with the settings of its public test: input size 1024 and confidence 0.25,
where it found damage on 90.5% of damaged solid-wood images and 83.9% of damaged painted-wood
images, and on 1.75% of undamaged furniture photos (``ai/training/ai1/docs``). It was trained
on close-up wood photos and has not been measured on room videos.

Settings come from the environment: ``JIMSSAK_DAMAGE_WEIGHTS`` (the detector's ``.pt``; without
it there is no damage check and found items stay ``ok``), ``JIMSSAK_AI1_PYTHON`` and
``JIMSSAK_AI1_DEVICE`` (shared with ``ai.service.ai1_adapter``).
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from ai.service import photos

log = logging.getLogger(__name__)

AI1_DIR = Path(__file__).resolve().parents[1] / "training" / "ai1"
WEIGHTS_ENV = "JIMSSAK_DAMAGE_WEIGHTS"
# The operating point and input size of the detector's public test.
CONF = 0.25
IMGSZ = 1024
# Room around the item's box, as a share of its size, so damage on its edge is kept.
PAD = 0.05
KIND_KO = {"hole": "구멍", "blister": "들뜸", "crack": "갈라짐", "scratch": "긁힘"}

# One finding: {"kind": "scratch", "confidence": 0.61, ...}. A detector takes photos (BGR
# arrays) and returns the findings of each photo, in order.
Detector = Callable[[Sequence[object]], list[list[dict]]]


@dataclass(frozen=True)
class NewDamage:
    """Damage seen after the move and not before it."""

    kinds: tuple[str, ...]
    confidence: float
    frame_index: int


def item_frames(seen, track: str | None) -> list[tuple[int, tuple[float, float, float, float]]]:
    """(frame, box) of the photos shown for ``track``, in the recognition's pixels."""
    frames = seen.views.get(track, {}) if track is not None else {}
    out = []
    for f in photos.pick_frames(frames, seen.size):
        box = photos._box(frames[f])
        if box is not None:
            out.append((f, box))
    return out


def tight_crop(frame, box, size):
    """The item in ``frame``: ``box`` (in ``size`` pixels) scaled to the frame, with a margin."""
    h, w = frame.shape[:2]
    sx, sy = w / float(size[0]), h / float(size[1])
    x1, y1, x2, y2 = box
    px, py = (x2 - x1) * PAD, (y2 - y1) * PAD
    left, top = max(0, int((x1 - px) * sx)), max(0, int((y1 - py) * sy))
    right, bottom = min(w, int((x2 + px) * sx) + 1), min(h, int((y2 + py) * sy) + 1)
    if right - left < 2 or bottom - top < 2:
        return None
    return frame[top:bottom, left:right]


def read_crops(video: Path, wanted: list[tuple[int, tuple]], size) -> list[object | None]:
    """Crops for (frame, box) pairs from ``video``; None where the frame could not be read."""
    import cv2

    capture = cv2.VideoCapture(str(video))
    out: list[object | None] = [None] * len(wanted)
    try:
        for i in sorted(range(len(wanted)), key=lambda k: wanted[k][0]):
            frame_index, box = wanted[i]
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = capture.read()
            if ok:
                out[i] = tight_crop(frame, box, size)
    finally:
        capture.release()
    return out


def judge(before: list[list[dict]], after: list[tuple[int, list[dict]]],
          conf: float = CONF) -> NewDamage | None:
    """New damage: a kind found on an after-move photo and on none of the before-move ones."""
    seen_before = {d["kind"] for found in before for d in found if d["confidence"] >= conf}
    new = [(d, f) for f, found in after for d in found
           if d["confidence"] >= conf and d["kind"] not in seen_before]
    if not new:
        return None
    new.sort(key=lambda t: -t[0]["confidence"])
    best, frame = new[0]
    kinds = tuple(dict.fromkeys(d["kind"] for d, _ in new))
    return NewDamage(kinds=kinds, confidence=round(float(best["confidence"]), 4), frame_index=frame)


class Checker:
    """``checker(before, after, pairs)`` → {item_id: NewDamage} for items with new damage.

    ``before``/``after`` are the comparison's recognized videos (``comparison.Seen``) and
    ``pairs`` are (item_id, before track, after track) of the items found again."""

    def __init__(self, before_video: Path, after_video: Path, detect: Detector,
                 conf: float = CONF):
        self.videos = (Path(before_video), Path(after_video))
        self.detect = detect
        self.conf = conf

    def __call__(self, before, after, pairs: list[tuple[str, str, str]]) -> dict[str, NewDamage]:
        wanted: list[list[tuple[int, tuple]]] = [[], []]
        index = []  # per pair: (before photo positions, after (frame, position))
        for _, b_track, a_track in pairs:
            spots = []
            for side, seen, track in ((0, before, b_track), (1, after, a_track)):
                shots = item_frames(seen, track)
                spots.append([(f, len(wanted[side]) + k) for k, (f, _) in enumerate(shots)])
                wanted[side] += shots
            index.append(tuple(spots))
        crops = [read_crops(self.videos[0], wanted[0], before.size),
                 read_crops(self.videos[1], wanted[1], after.size)]
        found: list[list[list[dict] | None]] = []
        for side in (0, 1):
            usable = [k for k, c in enumerate(crops[side]) if c is not None]
            results = self.detect([crops[side][k] for k in usable]) if usable else []
            side_found: list[list[dict] | None] = [None] * len(crops[side])
            for k, r in zip(usable, results, strict=True):
                side_found[k] = r
            found.append(side_found)
        out = {}
        for (item_id, _, _), (b, a) in zip(pairs, index, strict=True):
            before_found = [found[0][k] for _, k in b if found[0][k] is not None]
            after_found = [(f, found[1][k]) for f, k in a if found[1][k] is not None]
            # Without a before-move photo there is nothing to compare with.
            if not before_found or not after_found:
                continue
            new = judge(before_found, after_found, self.conf)
            if new is not None:
                out[item_id] = new
        return out


def subprocess_detector(weights: Path, python: str | None = None, device: str = "cpu",
                        conf: float = CONF, imgsz: int = IMGSZ) -> Detector:
    """A detector that runs ``predict_damage.py`` in AI 1's environment."""

    def detect(crops: Sequence[object]) -> list[list[dict]]:
        import cv2

        with tempfile.TemporaryDirectory() as folder:
            names = []
            for i, crop in enumerate(crops):
                name = f"{i:05d}.png"
                if not cv2.imwrite(str(Path(folder) / name), crop):
                    raise RuntimeError(f"could not write photo {name}")
                names.append(name)
            out = Path(folder) / "found.json"
            command = [python or sys.executable, "predict_damage.py", "--weights", str(weights),
                       "--images", folder, "--out", str(out), "--conf", str(conf),
                       "--imgsz", str(imgsz), "--device", device]
            result = subprocess.run(command, cwd=AI1_DIR, capture_output=True, text=True)
            if result.returncode != 0:
                raise RuntimeError(f"predict_damage.py failed: {result.stderr[-2000:]}")
            images = json.loads(out.read_text(encoding="utf-8"))["images"]
            return [images.get(name, []) for name in names]

    return detect


def from_env(before_video: Path, after_video: Path) -> Checker | None:
    """A checker set up from the environment, or None when ``JIMSSAK_DAMAGE_WEIGHTS`` is unset."""
    weights = os.environ.get(WEIGHTS_ENV)
    if not weights:
        return None
    if not Path(weights).is_file():
        raise RuntimeError(f"{WEIGHTS_ENV} points to a missing file: {weights}")
    detect = subprocess_detector(Path(weights), os.environ.get("JIMSSAK_AI1_PYTHON"),
                                 os.environ.get("JIMSSAK_AI1_DEVICE", "cpu"))
    return Checker(before_video, after_video, detect)
