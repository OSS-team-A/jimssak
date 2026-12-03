from pathlib import Path

from ai.service import worker as worker_module
from ai.service.worker import ResultCache, Worker


class StubBackend:
    def __init__(self, video: bytes):
        self.video = video
        self.sent = []

    def download(self, job, folder: Path) -> Path:
        path = folder / f"{job['video_id']}.mp4"
        path.write_bytes(self.video)
        return path

    def progress(self, analysis_id, value):
        pass

    def submit(self, analysis_id, body):
        self.sent.append(body)
        return {}


def body_for(analysis_id, video_id):
    return {"schema_version": "2.0", "analysis_id": analysis_id, "status": "completed",
            "progress": 1.0, "video": {"video_id": video_id, "duration_s": 2.0},
            "items": [{"item_id": "item-1", "label": "desk",
                       "snapshots": [{"time_ms": 100, "image_url": None, "bbox": [0, 0, 9, 9]}]}],
            "warnings": [], "error": None}


def test_same_file_reuses_the_stored_result(tmp_path, monkeypatch):
    calls = []

    def analyze(path, recognition, measure, *, analysis_id, video_id, **_):
        calls.append(analysis_id)
        return body_for(analysis_id, video_id)

    monkeypatch.setattr(worker_module, "analyze", analyze)
    backend = StubBackend(b"same video bytes")
    cache = ResultCache(tmp_path / "cache", "v1")
    worker = Worker(backend, lambda path: object(), measure=None, work_dir=tmp_path,
                    cache=cache)

    worker.handle({"analysis_id": "an_1", "video_id": "media_1"})
    second = worker.handle({"analysis_id": "an_2", "video_id": "media_2"})
    assert calls == ["an_1"]  # analyzed once
    assert second["analysis_id"] == "an_2" and second["video"]["video_id"] == "media_2"
    assert second["video"]["duration_s"] == 2.0
    assert second["items"][0]["snapshots"][0] == {"time_ms": 100, "image_url": None,
                                                  "bbox": [0, 0, 9, 9]}

    # Another file, or the same file under a new analyzer version, is analyzed again.
    backend.video = b"another video"
    worker.handle({"analysis_id": "an_3", "video_id": "media_3"})
    backend.video = b"same video bytes"
    worker.cache = ResultCache(tmp_path / "cache", "v2")
    worker.handle({"analysis_id": "an_4", "video_id": "media_4"})
    assert calls == ["an_1", "an_3", "an_4"]


def test_failed_results_are_not_stored(tmp_path):
    cache = ResultCache(tmp_path, "v1")
    cache.put("k", {"status": "failed"})
    assert cache.get("k") is None
