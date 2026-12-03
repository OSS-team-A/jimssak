"""Item photos cut from the room video at the times the AI analyzer reports.

The analyzer sends only `time_ms` (and optionally `bbox`, `outline`, `frame_size`) for each
snapshot; the backend captures that frame from the stored video with ffmpeg, so the analyzer
never uploads images. ffmpeg turns phone videos upright before filters run, so `bbox` and
`outline` are in upright pixels. With `outline`, the item's outline is drawn on the photo so the
user sees which thing it is; `frame_size` is the size those pixels were measured in (they are
scaled to the real frame).
"""

import shutil
import subprocess
import tempfile
from pathlib import Path

import imageio_ffmpeg

# Photos are shown on a phone; this keeps each JPG small.
MAX_WIDTH = 640
TIMEOUT_SECONDS = 15
# Outline drawing: the service's teal, a see-through fill and a solid line.
OUTLINE_RGB = (66, 223, 207)
FILL_ALPHA = 80


class SnapshotFailed(Exception):
    """The frame could not be captured: a time past the end, or a box outside the frame."""


class SnapshotCapture:
    def __init__(self, ffmpeg: str | None = None):
        self._ffmpeg = ffmpeg

    @property
    def ffmpeg(self) -> str:
        # A system ffmpeg if there is one, otherwise the binary bundled with imageio-ffmpeg.
        if self._ffmpeg is None:
            self._ffmpeg = shutil.which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe()
        return self._ffmpeg

    def _run(self, video: Path, time_ms: int, target: Path, filters: list[str],
             quality: str = "4") -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            done = subprocess.run(
                [self.ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                 "-ss", f"{time_ms / 1000:.3f}", "-i", str(video),
                 "-frames:v", "1", *(["-vf", ",".join(filters)] if filters else []),
                 "-q:v", quality, str(target)],
                capture_output=True, timeout=TIMEOUT_SECONDS, check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise SnapshotFailed(f"ffmpeg did not run: {exc}") from exc
        # ffmpeg writes nothing for a time past the end or a box outside the frame.
        if done.returncode != 0 or not target.is_file() or target.stat().st_size == 0:
            target.unlink(missing_ok=True)
            raise SnapshotFailed(done.stderr.decode("utf-8", "replace")[-300:])

    def capture(
        self, video: Path, time_ms: int, target: Path, bbox: list[int] | None = None,
        *, outline: list[list[int]] | None = None, frame_size: list[int] | None = None,
    ) -> None:
        if outline or frame_size:
            self._capture_drawn(video, time_ms, target, bbox, outline, frame_size)
            return
        filters = []
        if bbox is not None:
            x1, y1, x2, y2 = bbox
            filters.append(f"crop={x2 - x1}:{y2 - y1}:{x1}:{y1}")
        filters.append(f"scale='min({MAX_WIDTH},iw)':-2")
        self._run(video, time_ms, target, filters)

    def _capture_drawn(self, video: Path, time_ms: int, target: Path, bbox, outline,
                       frame_size) -> None:
        """Full frame from ffmpeg, then the outline drawn and the crop cut with Pillow."""
        from PIL import Image, ImageDraw

        with tempfile.TemporaryDirectory() as folder:
            # BMP: no compression to undo, which is the slow part for a full phone frame.
            full = Path(folder) / "frame.bmp"
            self._run(video, time_ms, full, [], quality="2")
            with Image.open(full) as opened:
                frame = opened.convert("RGB")
        w, h = frame.size
        sx, sy = (w / frame_size[0], h / frame_size[1]) if frame_size else (1.0, 1.0)
        line = max(3, round(min(w, h) / 160))
        left = top = 0
        if bbox is not None:
            box = (max(0, round(bbox[0] * sx)), max(0, round(bbox[1] * sy)),
                   min(w, round(bbox[2] * sx)), min(h, round(bbox[3] * sy)))
            if box[2] - box[0] < 2 or box[3] - box[1] < 2:
                raise SnapshotFailed(f"bbox outside the frame: {bbox}")
            # Cut first, then draw only on the part that is kept.
            frame, (left, top) = frame.crop(box), box[:2]
        if outline:
            points = [(x * sx - left, y * sy - top) for x, y in outline]
            layer = Image.new("RGBA", frame.size, (0, 0, 0, 0))
            draw = ImageDraw.Draw(layer)
            draw.polygon(points, fill=(*OUTLINE_RGB, FILL_ALPHA))
            draw.line([*points, points[0]], fill=(*OUTLINE_RGB, 255), width=line, joint="curve")
            frame = Image.alpha_composite(frame.convert("RGBA"), layer).convert("RGB")
        if frame.width > MAX_WIDTH:
            frame = frame.resize(
                (MAX_WIDTH, max(1, round(frame.height * MAX_WIDTH / frame.width))), Image.LANCZOS)
        target.parent.mkdir(parents=True, exist_ok=True)
        frame.save(target, "JPEG", quality=85)
