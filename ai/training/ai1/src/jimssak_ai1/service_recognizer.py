"""팀 서비스 분석기(ai/service/worker.py)에 꽂는 AI 1 인식 함수.

    python -m ai.service.worker --server ... --recognizer jimssak_ai1.service_recognizer:recognize

필요한 환경변수 (가중치는 Git이 아니라 Release에서 받는다)
  JIMSSAK_AI1_SEG_WEIGHTS      세그멘테이션 가중치(.pt) — 필수
  JIMSSAK_AI1_REID_HEAD        재식별 헤드(B2_reid_head_best.pt) — 없으면 재등장 연결 없이 트랙 단위
  JIMSSAK_AI1_RELINK_THRESHOLD 재등장 연결 코사인 임계값(서버 결과 tracking_thresholds 값).
                               하한 0.85가 적용된다(video_items.RELINK_MIN_THRESHOLD)
  JIMSSAK_AI1_DEVICE           cuda:0 / cpu (기본: GPU 있으면 cuda:0)
  JIMSSAK_AI1_WORK_DIR         중간 결과 폴더 (기본: 임시 폴더)
  JIMSSAK_AI1_MAX_FRAMES       (시험용) 앞 N프레임만 분석
PYTHONPATH에 ai/training/ai1/src 를 추가해야 import된다.

AI 2 규칙(회전 0, 긴 변 1920 축소, 그룹 ID, mask_rle, complete, 붙박이장 의심)은 ai2_adapter.py에
있다.
"""

from __future__ import annotations

import dataclasses
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from .ai2_adapter import build_measurement_input
from .common import PROJECT_ROOT

_EMBEDDERS: dict = {}


def _device() -> str:
    d = os.environ.get("JIMSSAK_AI1_DEVICE")
    if d:
        return d
    import torch

    return "cuda:0" if torch.cuda.is_available() else "cpu"


def recognize_to_dict(video_path: Path, video_id: str = "video") -> dict:
    """영상 → build_measurement_input 결과 dict (팀 레포 클래스 없이 동작).

    중간 결과는 작업마다 새 임시 폴더에 만들고 끝나면 지운다(분석기를 오래 켜 두어도 디스크가
    차지 않게). JIMSSAK_AI1_WORK_DIR는 그 임시 폴더를 만들 상위 폴더, JIMSSAK_AI1_KEEP_WORK=1이면
    지우지 않고 남긴다(문제 확인용)."""
    import shutil

    weights = os.environ["JIMSSAK_AI1_SEG_WEIGHTS"]
    parent = os.environ.get("JIMSSAK_AI1_WORK_DIR") or None
    if parent:
        Path(parent).mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="jimssak_ai1_", dir=parent))
    try:
        return _recognize_in(Path(video_path), video_id, weights, work)
    finally:
        if os.environ.get("JIMSSAK_AI1_KEEP_WORK") != "1":
            shutil.rmtree(work, ignore_errors=True)


def _recognize_in(video_path: Path, video_id: str, weights: str, work: Path) -> dict:
    dev = _device()
    subprocess.run(
        [
            sys.executable,
            "-u",
            str(PROJECT_ROOT / "infer.py"),
            "--video",
            str(video_path),
            "--video-id",
            video_id,
            "--label",
            "service",
            "--weights",
            weights,
            "--device",
            dev,
            "--output-root",
            str(work),
            "--run-name",
            "run",
            "--no-video",  # 서비스에는 결과 영상이 필요 없다(저장하면 느려짐)
        ]
        + (
            ["--max-frames", os.environ["JIMSSAK_AI1_MAX_FRAMES"]]
            if os.environ.get("JIMSSAK_AI1_MAX_FRAMES")
            else []
        )
        # 속도: N프레임마다 하나만 탐지·추적(1 = 모든 프레임)
        + (
            ["--vid-stride", os.environ["JIMSSAK_AI1_VID_STRIDE"]]
            if os.environ.get("JIMSSAK_AI1_VID_STRIDE")
            else []
        ),
        check=True,
        cwd=PROJECT_ROOT,
        env={**os.environ, "PYTHONPATH": str(PROJECT_ROOT / "src")},
    )
    run = work / "service" / "run"
    head = os.environ.get("JIMSSAK_AI1_REID_HEAD")
    from .video_items import effective_relink_threshold

    env_thr = os.environ.get("JIMSSAK_AI1_RELINK_THRESHOLD")
    thr = effective_relink_threshold(float(env_thr) if env_thr else None)
    emb = None
    if head:
        import torch

        from .reidentification.embedders import DinoBackbone, TrainedEmbedder
        from .video_items import embed_tracks, embedding_relink

        key = (head, dev)
        if key not in _EMBEDDERS:  # 분석기 프로세스 안에서 한 번만 불러 재사용
            name = torch.load(head, map_location="cpu", weights_only=False)["backbone"]
            _EMBEDDERS[key] = TrainedEmbedder(DinoBackbone(name, dev), Path(head))
        Z = embed_tracks(run, _EMBEDDERS[key])
        emb = run / "item_embeddings_trained.npz"
        np.savez(emb, **Z)
        embedding_relink(run, Z, thr, run / "relink_trained", "trained")
        items = run / "relink_trained" / "items.csv"
    else:
        items = run / "items.csv"  # 재등장 연결 없음: 트랙 = 측정 단위
    return build_measurement_input(
        run, items, video_id, embeddings_npz=emb, relink_threshold=thr if head else None,
        cfg=_speed_cfg(),
    )


def _speed_cfg() -> dict:
    """AI 2 측정 속도 조절(환경 변수, 없으면 ai2_adapter 기본값).
    JIMSSAK_AI1_VIEWS_PER_ITEM: 물건마다 보내는 장면 수,
    JIMSSAK_AI1_MAX_VIEW_FRAMES: 보내는 프레임 상한,
    JIMSSAK_AI1_POSE_STRIDE: AI 2가 카메라 위치를 추적할 프레임 간격(기본 12)."""
    cfg = {}
    for env, key in (("JIMSSAK_AI1_VIEWS_PER_ITEM", "views_per_item"),
                     ("JIMSSAK_AI1_MAX_VIEW_FRAMES", "max_annotated_frames"),
                     ("JIMSSAK_AI1_POSE_STRIDE", "pose_stride")):
        if os.environ.get(env):
            cfg[key] = int(os.environ[env])
    return cfg


def recognize(video_path: Path):
    """ai.service.pipeline.Recognizer 규약: 영상 경로 → Recognition."""
    from ai.measurement.moving_contract import VideoInput
    from ai.service.pipeline import NoFurniture, Recognition

    res = recognize_to_dict(Path(video_path))
    if not res["video_input"]["views"]:
        raise NoFurniture
    vi = VideoInput.model_validate(res["video_input"])
    kw = {"video": vi, "confidences": res["confidences"]}
    names = {f.name for f in dataclasses.fields(Recognition)}
    if "review_codes" in names:  # AI 2가 Recognition에 review_codes 필드를 추가하면 그대로 전달
        kw["review_codes"] = res["extra"]["review_codes"]
    rec = Recognition(**kw)
    if "review_codes" not in names:
        rec.ai1_extra = res["extra"]  # 필드가 생기기 전까지 임시 속성으로 전달(붙박이장 의심 등)
    return rec
