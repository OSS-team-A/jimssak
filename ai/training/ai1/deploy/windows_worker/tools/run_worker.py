"""짐싹 AI 분석기 실행기(start.bat이 부른다).

- worker.env를 읽어 팀 분석기(python -m ai.service.worker)를 띄운다.
  인식은 AI 1(jimssak_ai1.service_recognizer:recognize), 크기 측정은 AI 2(Depth Anything V2).
- 화면과 logs/worker-YYYYMMDD.log에 같은 내용을 남긴다.
- 분석기가 멈추면 30초 뒤 다시 띄운다(빨리 반복해서 죽으면 최대 5분까지 간격을 늘림). --once는 다시
띄우지
않음.
- DEVICE=cuda인데 GPU를 못 쓰면 CPU로 바꾸지 않고 멈춘다(10분 제한 안에 못 끝나 사용자 분석이
실패하기
때문).
멈추기: 이 창에서 Ctrl+C (자동 시작으로 띄운 경우 stop.bat)
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_env import (  # noqa: E402
    LOGS,
    TEAM,
    WORK,
    ConfigError,
    build_env,
    missing_files,
    read_config,
)

RECOGNIZER = "jimssak_ai1.service_recognizer:recognize"


class Log:
    def __init__(self):
        LOGS.mkdir(exist_ok=True)
        self.day, self.f = None, None

    def __call__(self, line: str):
        day = datetime.now().strftime("%Y%m%d")
        if day != self.day:
            if self.f:
                self.f.close()
            self.f = open(LOGS / f"worker-{day}.log", "a", encoding="utf-8")
            self.day = day
        line = line.rstrip("\n")
        print(line, flush=True)
        self.f.write(line + "\n")
        self.f.flush()


def gpu_ok(python: str) -> tuple[bool, str]:
    code = (
        "import torch;ok=torch.cuda.is_available();"
        "print(torch.__version__, ok, torch.cuda.get_device_name(0) if ok else '-')"
    )
    r = subprocess.run([python, "-c", code], capture_output=True, text=True)
    out = (r.stdout or r.stderr).strip().splitlines()
    msg = out[-1] if out else "(출력 없음)"
    return r.returncode == 0 and " True " in f" {msg} ", msg


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="짐싹 AI 분석기 실행")
    ap.add_argument("--once", action="store_true", help="작업 하나만 처리하고 끝낸다(시험용)")
    a = ap.parse_args(argv)
    log = Log()
    try:
        cfg = read_config()
    except ConfigError as e:
        log(f"[오류] {e}")
        return 2
    if not cfg["ANALYSIS_WORKER_KEY"]:
        log(
            "[오류] worker.env의 ANALYSIS_WORKER_KEY가 비어 있습니다. "
            "백엔드 담당자에게 받은 키를 넣으세요."
        )
        return 2
    miss = missing_files()
    if miss:
        log("[오류] 묶음 파일이 빠졌습니다:\n  " + "\n  ".join(miss))
        return 2
    py = sys.executable
    if cfg["DEVICE"] == "cuda":
        ok, msg = gpu_ok(py)
        log(f"GPU 확인: {msg}")
        if not ok:
            log(
                "[오류] DEVICE=cuda인데 GPU를 쓸 수 없습니다. selftest.bat 결과를 확인하세요. "
                "CPU로 바꾸지 않습니다."
            )
            return 3
    WORK.mkdir(exist_ok=True)
    env = build_env(cfg)
    cmd = [
        py,
        "-u",
        "-m",
        "ai.service.worker",
        "--server",
        cfg["SERVER_URL"],
        "--recognizer",
        RECOGNIZER,
        "--device",
        cfg["DEVICE"],
        "--region",
        cfg["REGION"],
        "--poll",
        cfg["POLL_SECONDS"],
    ] + (["--once"] if a.once else [])
    log(
        f"=== 분석기 시작 {datetime.now():%Y-%m-%d %H:%M:%S} | 서버 {cfg['SERVER_URL']} "
        f"| 장치 {cfg['DEVICE']}"
        f"{' | 작업 하나만(--once)' if a.once else ''}"
    )
    delay = 30
    while True:
        started = time.time()
        p = subprocess.Popen(
            cmd,
            cwd=TEAM,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        try:
            for line in p.stdout:
                log(line)
            rc = p.wait()
        except KeyboardInterrupt:
            log("Ctrl+C — 분석기를 멈춥니다")
            p.terminate()
            try:
                p.wait(10)
            except subprocess.TimeoutExpired:
                p.kill()
            return 0
        if a.once:
            log(f"=== 끝(종료 코드 {rc})")
            return rc
        ran = time.time() - started
        delay = 30 if ran > 600 else min(delay * 2, 300) if ran < 60 else 30
        log(
            f"[경고] 분석기가 종료됨(코드 {rc}, {ran:.0f}초 실행). {delay}초 뒤 다시 시작합니다. "
            "멈추려면 Ctrl+C"
        )
        try:
            time.sleep(delay)
        except KeyboardInterrupt:
            log("Ctrl+C — 다시 시작하지 않고 끝냅니다")
            return 0


if __name__ == "__main__":
    raise SystemExit(main())
