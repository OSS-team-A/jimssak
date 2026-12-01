"""중간 결과 스냅샷 — 긴 실행 도중 일정 간격(기본 4시간)마다 '지금까지의 결과'를 작은 압축으로
남긴다.

포함: PROGRESS.md(단계 상태·모델별 epoch 진행·검증 mAP 최고값·남은 epoch 추정), state.json,
stage_status.csv,
      로그, 데이터 통계, 끝난 평가·비교표·보고서, 학습 곡선(results.csv), 지금까지의 best.pt.
제외: 데이터셋 이미지, last.pt 등 큰 파일.
위치: outputs/partial/jimssak_partial_<run>_<번호>_<시각>.tar.gz
학습 중인 모델의 best.pt는 쓰는 도중일 수 있어 zip 형식 검사를 통과한 것만 넣는다.
수동으로 지금 바로 만들기:  python -m jimssak_ai1.snapshot --run outputs/<run 폴더>
"""

from __future__ import annotations

import argparse
import csv
import tarfile
import threading
import zipfile
from datetime import datetime
from pathlib import Path

from .common import PROJECT_ROOT, log, read_json

SMALL_SUFFIX = {".json", ".csv", ".md", ".png", ".jpg", ".txt", ".yaml", ".jsonl", ".log"}
SKIP_DIRS = {"items", "mask_samples", "tracks", "evidence"}


def _progress_md(run: Path) -> str:
    st = read_json(run / "state.json") if (run / "state.json").is_file() else {"stages": {}}
    created = st.get("created_at", "")
    L = [
        f"# 중간 진행 상황 — {run.name}",
        "",
        f"- 스냅샷 시각: {datetime.now().isoformat(timespec='seconds')}",
        f"- 실행 시작: {created}",
        "- 아래 수치는 이 시점까지 실제로 기록된 값이다(학습 중 모델은 미완료).",
        "",
        "## 단계",
        "| 단계 | 상태 | 초 |",
        "|---|---|---|",
    ]
    for k, v in st.get("stages", {}).items():
        L.append(f"| {k} | {v.get('status')} | {v.get('seconds', '')} |")
    L += [
        "",
        "## 학습 중·학습된 모델 (Ultralytics results.csv)",
        "| 모델 | epoch 완료/계획 | 검증 mAP50-95 최고(마스크 또는 박스) | 최근 epoch 평균 "
        "시간(초) | 남은 시간 추정(시간) |",
        "|---|---|---|---|---|",
    ]
    for rd in sorted((run / "models" / "yolo").glob("*")):
        rc = rd / "results.csv"
        if not rc.is_file():
            continue
        with open(rc, encoding="utf-8") as f:
            rows = [{k.strip(): v.strip() for k, v in r.items()} for r in csv.DictReader(f)]
        if not rows:
            continue
        key = "metrics/mAP50-95(M)" if "metrics/mAP50-95(M)" in rows[0] else "metrics/mAP50-95(B)"
        best = max((float(r[key]) for r in rows if r.get(key)), default=None)
        planned = None
        ay = rd / "args.yaml"
        if ay.is_file():
            import yaml

            planned = (yaml.safe_load(ay.read_text(encoding="utf-8")) or {}).get("epochs")
        times = [float(r["time"]) for r in rows if r.get("time")]
        per = None
        if len(times) >= 2:
            d = [b - a for a, b in zip(times, times[1:]) if b > a][-5:]
            per = sum(d) / len(d) if d else None
        left = round(per * (planned - len(rows)) / 3600, 2) if per and planned else None
        L.append(
            f"| {rd.name} | {len(rows)}/{planned} | {round(best, 4) if best is not None else ''} | "
            f"{round(per, 1) if per else ''} | {left if left is not None else ''} |"
        )
    L += ["", "남은 시간은 최근 epoch 시간 × 남은 epoch(조기 종료·평가 단계 제외) — 추정."]
    return "\n".join(L) + "\n"


def _valid_pt(p: Path) -> bool:
    try:
        return zipfile.is_zipfile(p)
    except OSError:
        return False


def make_snapshot(run: Path, idx: int | None = None) -> Path:
    run = Path(run)
    outdir = PROJECT_ROOT / "outputs" / "partial"
    outdir.mkdir(parents=True, exist_ok=True)
    if idx is None:
        idx = len(list(outdir.glob(f"jimssak_partial_{run.name}_*.tar.gz"))) + 1
    (run / "PROGRESS.md").write_text(_progress_md(run), encoding="utf-8")
    dst = (
        outdir
        / f"jimssak_partial_{run.name}_{idx:02d}_{datetime.now().strftime('%Y%m%d-%H%M%S')}.tar.gz"
    )
    tmp = dst.with_suffix(".part")
    n = 0
    with tarfile.open(tmp, "w:gz") as t:
        for p in sorted(run.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(run)
            if any(x in SKIP_DIRS for x in rel.parts):
                continue
            ok = p.suffix.lower() in SMALL_SUFFIX and p.stat().st_size < 50 * 2**20
            if p.name == "best.pt":
                ok = _valid_pt(p)
            if not ok:
                continue
            try:
                t.add(str(p), arcname=f"{run.name}/{rel.as_posix()}")
                n += 1
            except OSError:
                pass  # 쓰는 중인 파일은 다음 스냅샷에서
    tmp.replace(dst)
    log(f"  [중간 결과] {dst} ({dst.stat().st_size / 2**20:.1f} MiB, 파일 {n}개)")
    return dst


class Snapshotter:
    """백그라운드 스레드: every_hours마다 make_snapshot. 실행이 끝나면 멈춘다."""

    def __init__(self, run: Path, every_hours: float):
        self.run, self.every = Path(run), every_hours * 3600
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._loop, daemon=True, name="snapshot")

    def _loop(self):
        k = 0
        while not self._stop.wait(self.every):
            k += 1
            try:
                make_snapshot(self.run, k)
            except Exception as e:  # 스냅샷 실패는 학습을 멈추지 않는다
                log(f"  [중간 결과] 만들기 실패(학습은 계속): {e!r}")

    def start(self):
        self._t.start()
        log(f"  중간 결과 스냅샷: {self.every / 3600:g}시간마다 outputs/partial/ 에 생성")
        return self

    def stop(self):
        self._stop.set()


def main(argv=None):
    ap = argparse.ArgumentParser(description="지금까지의 결과로 중간 스냅샷 1개 만들기")
    ap.add_argument("--run", required=True, type=Path)
    a = ap.parse_args(argv)
    print(make_snapshot(a.run if a.run.is_absolute() else PROJECT_ROOT / a.run))


if __name__ == "__main__":
    main()
