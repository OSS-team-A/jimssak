"""짐싹 AI 분석기(윈도우 묶음) 공통 설정: worker.env 읽기, 경로, 환경변수.

묶음 폴더 구조
  app/team/ai/...                     팀 레포 AI 코드(분석기·AI 2 측정)
  app/team/outputs/depth-checkpoints/ AI 2 깊이 모델(Depth Anything V2 Metric Indoor Small)
  app/ai1/                            AI 1 코드(infer.py, src/jimssak_ai1, configs)
  models/ai1/                         AI 1 가중치(세그멘테이션, 재식별 헤드)
  models/hf/                          재식별 백본(DINOv2) 캐시 — 인터넷 없이 불러온다
  .venv/ logs/ work/                  설치·실행 중 생기는 폴더
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEAM = ROOT / "app" / "team"
AI1 = ROOT / "app" / "ai1"
SEG_WEIGHTS = ROOT / "models" / "ai1" / "B1_seg_best.pt"
REID_HEAD = ROOT / "models" / "ai1" / "B2_reid_head_best.pt"
HF_HOME = ROOT / "models" / "hf"
DEPTH_DIR = TEAM / "outputs" / "depth-checkpoints" / "depth-anything-v2"
LOGS = ROOT / "logs"
WORK = ROOT / "work"
ENV_FILE = ROOT / "worker.env"

DEFAULTS = {
    "SERVER_URL": "https://api.kyooo.shop",
    "ANALYSIS_WORKER_KEY": "",
    "DEVICE": "cuda",
    "TORCH_VARIANT": "cu128",
    "POLL_SECONDS": "5",
    "REGION": "kr",
    "RELINK_THRESHOLD": "",
    # 1이면 같은 영상 파일(바이트까지 같음)은 저장해 둔 결과를 다시 보낸다(분석 생략)
    "RESULT_CACHE": "1",
    # 속도 조절(비우면 기본값): AI 1이 몇 프레임마다 하나를 볼지,
    # AI 2로 보낼 장면 수·카메라 추적 간격
    # 3 = 3프레임마다 하나(2026-12-03 시연·개발용 방 영상: 찾은 물건 유지, 인식 시간 약 1/2.4)
    "VID_STRIDE": "3",
    "VIEWS_PER_ITEM": "",
    "MAX_VIEW_FRAMES": "",
    "POSE_STRIDE": "",
}
RESULT_CACHE_DIR = ROOT / "cache" / "results"
# 결과를 다시 써도 되는지 가르는 버전에서 뺄 파일(사람이 고칠 수 있고 실행에 안 쓰임)
NOT_IN_VERSION = {"README_KO.txt", "worker.env.example"}


def package_version() -> str:
    """묶음의 코드·모델 파일 SHA-256 목록(MANIFEST.json)으로 만든 버전. 새 묶음이면 바뀐다."""
    import hashlib
    import json

    try:
        files = json.loads((ROOT / "MANIFEST.json").read_text(encoding="utf-8"))["files"]
    except (OSError, ValueError, KeyError):
        return "unknown"
    parts = sorted(f"{k}={v['sha256']}" for k, v in files.items() if k not in NOT_IN_VERSION)
    return hashlib.sha256(";".join(parts).encode()).hexdigest()[:16]


class ConfigError(Exception):
    pass


def read_config(path: Path = ENV_FILE) -> dict:
    """KEY=VALUE 줄만 읽는다(# 주석, 빈 줄 무시). 값 양끝 따옴표는 뗀다."""
    if not path.is_file():
        raise ConfigError(f"설정 파일이 없습니다: {path}\n  setup.bat을 먼저 실행하세요.")
    cfg = dict(DEFAULTS)
    for n, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if "=" not in s:
            raise ConfigError(f"{path.name} {n}번째 줄 형식이 틀렸습니다(KEY=값): {s}")
        k, v = s.split("=", 1)
        cfg[k.strip()] = v.strip().strip('"').strip("'")
    dev = cfg["DEVICE"].lower()
    if dev not in ("cuda", "cpu"):
        raise ConfigError(f"DEVICE는 cuda 또는 cpu여야 합니다: {cfg['DEVICE']}")
    cfg["DEVICE"] = dev
    if cfg["REGION"] not in ("kr", "us"):
        raise ConfigError(f"REGION은 kr 또는 us여야 합니다: {cfg['REGION']}")
    try:
        if float(cfg["POLL_SECONDS"]) <= 0:
            raise ValueError
    except ValueError:
        raise ConfigError(f"POLL_SECONDS는 양수여야 합니다: {cfg['POLL_SECONDS']}") from None
    if cfg["RELINK_THRESHOLD"]:
        try:
            float(cfg["RELINK_THRESHOLD"])
        except ValueError:
            raise ConfigError(
                f"RELINK_THRESHOLD는 숫자이거나 비워야 합니다: {cfg['RELINK_THRESHOLD']}"
            ) from None
    return cfg


def missing_files() -> list[str]:
    need = [
        SEG_WEIGHTS,
        REID_HEAD,
        DEPTH_DIR / "config.json",
        DEPTH_DIR / "preprocessor_config.json",
        DEPTH_DIR / "model.safetensors",
        TEAM / "ai" / "service" / "worker.py",
        AI1 / "infer.py",
        AI1 / "src" / "jimssak_ai1" / "service_recognizer.py",
    ]
    return [str(p) for p in need if not p.is_file()]


def build_env(cfg: dict, base: dict | None = None) -> dict:
    """분석기 프로세스에 줄 환경변수. 키는 명령줄이 아니라 환경변수로만 넘긴다."""
    env = dict(os.environ if base is None else base)
    env.update(
        {
            "PYTHONPATH": os.pathsep.join([str(TEAM), str(AI1 / "src")]),
            "PYTHONUTF8": "1",
            "PYTHONIOENCODING": "utf-8",
            "HF_HOME": str(HF_HOME),
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "JIMSSAK_AI1_SEG_WEIGHTS": str(SEG_WEIGHTS),
            "JIMSSAK_AI1_REID_HEAD": str(REID_HEAD),
            "JIMSSAK_AI1_DEVICE": "cuda:0" if cfg["DEVICE"] == "cuda" else "cpu",
            "JIMSSAK_AI1_WORK_DIR": str(WORK),
            "ANALYSIS_WORKER_KEY": cfg["ANALYSIS_WORKER_KEY"],
        }
    )
    for key, var in (("VID_STRIDE", "JIMSSAK_AI1_VID_STRIDE"),
                     ("VIEWS_PER_ITEM", "JIMSSAK_AI1_VIEWS_PER_ITEM"),
                     ("MAX_VIEW_FRAMES", "JIMSSAK_AI1_MAX_VIEW_FRAMES"),
                     ("POSE_STRIDE", "JIMSSAK_AI1_POSE_STRIDE")):
        if cfg.get(key):
            env[var] = str(cfg[key])
        else:
            env.pop(var, None)
    if cfg.get("RESULT_CACHE", "1") == "1":
        env["ANALYSIS_RESULT_CACHE_DIR"] = str(RESULT_CACHE_DIR)
        env["ANALYSIS_RESULT_CACHE_VERSION"] = package_version()
    else:
        env.pop("ANALYSIS_RESULT_CACHE_DIR", None)
    if cfg.get("RELINK_THRESHOLD"):
        env["JIMSSAK_AI1_RELINK_THRESHOLD"] = cfg["RELINK_THRESHOLD"]
    else:
        env.pop("JIMSSAK_AI1_RELINK_THRESHOLD", None)
    return env


def apply_env_here(cfg: dict) -> None:
    """이 프로세스 안에서 바로 import해 쓸 때(점검 스크립트)."""
    import sys

    os.environ.update(build_env(cfg))
    for p in (str(AI1 / "src"), str(TEAM)):
        if p not in sys.path:
            sys.path.insert(0, p)
