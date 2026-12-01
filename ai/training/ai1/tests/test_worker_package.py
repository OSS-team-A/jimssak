"""윈도우 분석기 묶음(deploy/windows_worker) 설정 읽기·환경변수 테스트."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "deploy" / "windows_worker" / "tools"))

import common_env as ce  # noqa: E402


def test_read_config_defaults_and_bom(tmp_path):
    p = tmp_path / "worker.env"
    p.write_bytes(
        "﻿# 주석\r\nANALYSIS_WORKER_KEY=\"abc\"\r\nDEVICE=CUDA\r\n\r\nRELINK_THRESHOLD=\r\n".encode()
    )
    cfg = ce.read_config(p)
    assert cfg["ANALYSIS_WORKER_KEY"] == "abc"
    assert cfg["DEVICE"] == "cuda"
    assert cfg["SERVER_URL"] == "https://api.kyooo.shop"
    assert cfg["RELINK_THRESHOLD"] == ""


@pytest.mark.parametrize(
    "line", ["DEVICE=gpu", "REGION=jp", "POLL_SECONDS=0", "RELINK_THRESHOLD=abc", "no_equals"]
)
def test_read_config_rejects(tmp_path, line):
    p = tmp_path / "worker.env"
    p.write_text(line + "\n", encoding="utf-8")
    with pytest.raises(ce.ConfigError):
        ce.read_config(p)


def test_build_env_key_only_in_env():
    cfg = dict(ce.DEFAULTS, ANALYSIS_WORKER_KEY="secret", DEVICE="cpu", RELINK_THRESHOLD="0.9")
    env = ce.build_env(cfg, base={"JIMSSAK_AI1_RELINK_THRESHOLD": "0.1"})
    assert env["ANALYSIS_WORKER_KEY"] == "secret"
    assert env["JIMSSAK_AI1_DEVICE"] == "cpu"
    assert env["JIMSSAK_AI1_RELINK_THRESHOLD"] == "0.9"
    assert env["HF_HUB_OFFLINE"] == "1"
    env2 = ce.build_env(dict(cfg, RELINK_THRESHOLD="", DEVICE="cuda"),
                        base={"JIMSSAK_AI1_RELINK_THRESHOLD": "0.1"})
    assert "JIMSSAK_AI1_RELINK_THRESHOLD" not in env2  # 비우면 기본 하한(0.85)
    assert env2["JIMSSAK_AI1_DEVICE"] == "cuda:0"
