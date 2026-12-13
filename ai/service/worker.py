"""AI analyzer worker: take jobs from the backend, analyze the video, send the result.

Uses the backend's internal API (``backend/app/api/analysis_worker.py``):
claim → download video → progress → result (v2.0). After-move comparisons
(``/api/v1/internal/comparisons``) are taken when no analysis is waiting: both videos are
recognized and each confirmed item is looked for in the after-move video
(``ai.service.comparison``); with ``JIMSSAK_DAMAGE_WEIGHTS`` set, items found again are also
checked for new damage (``ai.service.damage``). Run it next to the backend::

    ANALYSIS_WORKER_KEY=... python -m ai.service.worker --server http://localhost:8000 \
        --recognizer my_package.recognition:recognize

Without a recognition stage, ``--prepared-job job.json`` reuses the observations of a
measurement job (for testing with a known video). ``--once`` handles at most one job.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

import httpx

from ai.service import comparison, damage, result_v2
from ai.service.pipeline import (
    SERVICE_DEPTH_MODEL,
    NoFurniture,
    Recognizer,
    analyze,
    load_recognizer,
    prepared_job,
)

API = "/api/v1/internal/analyses"
COMPARISONS = "/api/v1/internal/comparisons"
log = logging.getLogger("ai.worker")

FAILURES = {
    "no_furniture_found": ("가구를 찾지 못했어요. 가구 전체가 보이도록 천천히 다시 촬영해 주세요",
                           True),
    "recognition_failed": ("영상에서 가구를 인식하지 못했어요. 다시 촬영해 주세요", True),
    "measurement_failed": ("가구 크기를 재지 못했어요. 가구 주위를 천천히 돌며 다시 촬영해 주세요",
                           True),
    "comparison_failed": ("이사 후 영상을 비교하지 못했어요. 다시 시도하거나 다시 촬영해 주세요",
                          True),
}


class Stale(Exception):
    """The backend no longer expects this job (video replaced, timed out or finished)."""


class Backend:
    """Thin client over the internal API. ``client`` is any ``httpx.Client``."""

    def __init__(self, client: httpx.Client, key: str):
        self.client = client
        self.headers = {"X-Worker-Key": key}

    def _check(self, response: httpx.Response) -> httpx.Response:
        if response.status_code == 409:
            raise Stale(response.text)
        response.raise_for_status()
        return response

    def claim(self) -> dict | None:
        response = self._check(self.client.post(f"{API}/claim", headers=self.headers))
        return None if response.status_code == 204 else response.json()

    def download(self, job: dict, folder: Path) -> Path:
        suffix = ".mov" if job.get("content_type") == "video/quicktime" else ".mp4"
        return self.fetch(job["video_url"], folder / f"{job['video_id']}{suffix}")

    def fetch(self, url: str, path: Path) -> Path:
        with self.client.stream("GET", url, headers=self.headers) as response:
            self._check(response)
            if response.headers.get("content-type") == "video/quicktime":
                path = path.with_suffix(".mov")
            with path.open("wb") as handle:
                for chunk in response.iter_bytes():
                    handle.write(chunk)
        return path

    def claim_comparison(self) -> dict | None:
        response = self._check(self.client.post(f"{COMPARISONS}/claim", headers=self.headers))
        return None if response.status_code == 204 else response.json()

    def comparison_progress(self, comparison_id: str, value: float) -> None:
        self._check(self.client.post(f"{COMPARISONS}/{comparison_id}/progress",
                                     headers=self.headers, json={"progress": round(value, 3)}))

    def submit_comparison(self, comparison_id: str, body: dict) -> dict:
        return self._check(self.client.post(f"{COMPARISONS}/{comparison_id}/result",
                                            headers=self.headers, json=body)).json()

    def progress(self, analysis_id: str, value: float) -> None:
        self._check(self.client.post(f"{API}/{analysis_id}/progress", headers=self.headers,
                                     json={"progress": round(value, 3)}))

    def submit(self, analysis_id: str, body: dict) -> dict:
        return self._check(self.client.post(f"{API}/{analysis_id}/result",
                                            headers=self.headers, json=body)).json()


def default_measure(device: str = "auto") -> Callable:
    """``estimate_video`` with one Depth Anything V2 model, loaded on first use."""
    state = {}

    def measure(clip):
        from ai.measurement.metric_depth import MetricDepth
        from ai.measurement.moving_video import estimate_video
        if "model" not in state:
            state["model"] = MetricDepth(SERVICE_DEPTH_MODEL, device=device)
        return estimate_video(clip, state["model"])

    return measure


class ResultCache:
    """Completed results by video file, so the very same file is not analyzed twice.

    The key is the file's SHA-256 plus ``version`` (set it to the analyzer's code and model
    version, so a new analyzer does not reuse old results). Only the same bytes match: a video
    that was re-encoded or filmed again is analyzed as usual.
    """

    def __init__(self, folder: Path, version: str):
        self.folder = Path(folder)
        self.version = version

    def key(self, path: Path) -> str:
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
        return hashlib.sha256(f"{self.version}:{digest.hexdigest()}".encode()).hexdigest()

    def get(self, key: str) -> dict | None:
        path = self.folder / f"{key}.json"
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def put(self, key: str, body: dict) -> None:
        if body.get("status") != "completed":
            return
        self.folder.mkdir(parents=True, exist_ok=True)
        temp = self.folder / f"{key}.tmp"
        temp.write_text(json.dumps(body, ensure_ascii=False), encoding="utf-8")
        temp.replace(self.folder / f"{key}.json")


def _reuse(cached: dict, job: dict) -> dict:
    """A stored result sent for another job: its IDs, and photo addresses left to the backend."""
    body = json.loads(json.dumps(cached))
    body["analysis_id"] = job["analysis_id"]
    body["video"] = {**body.get("video", {}), "video_id": job["video_id"]}
    for item in body.get("items", []):
        for shot in item.get("snapshots", []):
            shot["image_url"] = None
    return body


class Worker:
    def __init__(self, backend: Backend, recognizer: Recognizer, measure: Callable, *,
                 region: str = "kr", work_dir: Path | None = None,
                 cache: ResultCache | None = None,
                 damage_check: Callable[[Path, Path], object] | None = damage.from_env):
        """``damage_check``: (before video, after video) → damage checker for the comparison, or
        None for no damage check (found items stay ``ok``)."""
        self.backend = backend
        self.recognizer = recognizer
        self.measure = measure
        self.region = region
        self.work_dir = work_dir
        self.cache = cache
        self.damage_check = damage_check or (lambda _before, _after: None)

    def _fail(self, job: dict, code: str) -> dict:
        message, retryable = FAILURES[code]
        return result_v2.failed(analysis_id=job["analysis_id"], video_id=job["video_id"],
                                code=code, message=message, retryable=retryable)

    def handle(self, job: dict) -> dict:
        """Analyze one claimed job and return the result that was sent."""
        analysis_id = job["analysis_id"]
        with tempfile.TemporaryDirectory(dir=self.work_dir) as folder:
            path = self.backend.download(job, Path(folder))
            self.backend.progress(analysis_id, 0.05)
            key = self.cache.key(path) if self.cache else None
            cached = self.cache.get(key) if key else None
            if cached is not None:
                body = _reuse(cached, job)
                self.backend.submit(analysis_id, body)
                log.info("%s: same video as before, stored result sent (%d items)",
                         analysis_id, len(body["items"]))
                return body
            try:
                recognition = self.recognizer(path)
            except NoFurniture:
                body = self._fail(job, "no_furniture_found")
            except Exception:
                log.exception("recognition failed for %s", analysis_id)
                body = self._fail(job, "recognition_failed")
            else:
                self.backend.progress(analysis_id, 0.2)
                try:
                    body = analyze(path, recognition, self.measure, analysis_id=analysis_id,
                                   video_id=job["video_id"], region=self.region,
                                   progress=lambda v: self.backend.progress(analysis_id, v))
                except NoFurniture:
                    body = self._fail(job, "no_furniture_found")
                except Stale:
                    raise
                except Exception:
                    log.exception("measurement failed for %s", analysis_id)
                    body = self._fail(job, "measurement_failed")
        self.backend.submit(analysis_id, body)
        if key:
            self.cache.put(key, body)
        log.info("%s: %s, %d items", analysis_id, body["status"], len(body["items"]))
        return body

    def handle_comparison(self, job: dict) -> dict:
        """Compare one claimed after-move job and return the result that was sent."""
        cid = job["comparison_id"]
        with tempfile.TemporaryDirectory(dir=self.work_dir) as folder:
            before = self.backend.fetch(job["before_video_url"], Path(folder) / "before.mp4")
            after = self.backend.fetch(job["after_video_url"], Path(folder) / "after.mp4")
            self.backend.comparison_progress(cid, 0.05)
            try:
                before_rec = self.recognizer(before)
                self.backend.comparison_progress(cid, 0.45)
                after_rec = self.recognizer(after)
                self.backend.comparison_progress(cid, 0.85)
            except NoFurniture:
                body = comparison.failed(job, "no_furniture_found",
                                         FAILURES["no_furniture_found"][0])
            except Exception:
                log.exception("recognition failed for %s", cid)
                body = comparison.failed(job, "comparison_failed",
                                         FAILURES["comparison_failed"][0])
            else:
                body = comparison.compare(job, before_rec, after_rec,
                                          before_fps=result_v2.video_info(before)[0],
                                          after_fps=result_v2.video_info(after)[0],
                                          damage=self.damage_check(before, after))
        self.backend.submit_comparison(cid, body)
        log.info("%s: %s, %d items", cid, body["status"], len(body["items"]))
        return body

    def run_once(self) -> dict | None:
        job = self.backend.claim()
        if job is not None:
            try:
                return self.handle(job)
            except Stale:
                log.warning("%s is no longer current; result dropped", job["analysis_id"])
                return None
        job = self.backend.claim_comparison()
        if job is None:
            return None
        try:
            return self.handle_comparison(job)
        except Stale:
            log.warning("%s is no longer current; result dropped", job["comparison_id"])
            return None

    def run_forever(self, poll_s: float = 5.0) -> None:
        while True:
            try:
                if self.run_once() is None:
                    time.sleep(poll_s)
            except httpx.HTTPError as exc:
                log.warning("backend unreachable: %s", exc)
                time.sleep(poll_s)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--server", default="http://localhost:8000")
    parser.add_argument("--key", default=os.environ.get("ANALYSIS_WORKER_KEY"),
                        help="defaults to $ANALYSIS_WORKER_KEY")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--recognizer", help="package.module:function")
    source.add_argument("--prepared-job", type=Path, help="measurement job file to replay")
    parser.add_argument("--region", choices=("kr", "us"), default="kr")
    parser.add_argument("--device", choices=("auto", "mps", "cpu", "cuda"), default="auto")
    parser.add_argument("--poll", type=float, default=5.0, help="seconds between checks")
    parser.add_argument("--once", action="store_true", help="handle at most one job")
    parser.add_argument("--result-cache", type=Path,
                        default=os.environ.get("ANALYSIS_RESULT_CACHE_DIR") or None,
                        help="keep completed results here and reuse them for the same file")
    args = parser.parse_args(argv)
    if not args.key:
        parser.error("--key or ANALYSIS_WORKER_KEY is required")
    weights = os.environ.get(damage.WEIGHTS_ENV)
    if weights and not Path(weights).is_file():
        parser.error(f"{damage.WEIGHTS_ENV} points to a missing file: {weights}")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    log.info("after-move damage check: %s", weights or f"off (set {damage.WEIGHTS_ENV})")
    recognizer = (load_recognizer(args.recognizer) if args.recognizer
                  else prepared_job(args.prepared_job))
    with httpx.Client(base_url=args.server, timeout=60) as client:
        cache = (ResultCache(args.result_cache,
                             os.environ.get("ANALYSIS_RESULT_CACHE_VERSION", "unversioned"))
                 if args.result_cache else None)
        worker = Worker(Backend(client, args.key), recognizer, default_measure(args.device),
                        region=args.region, cache=cache)
        if args.once:
            body = worker.run_once()
            log.info("no job waiting" if body is None else f"sent {body['status']}")
        else:
            worker.run_forever(args.poll)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
