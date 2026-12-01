#!/usr/bin/env python
"""윈도우 GPU PC용 짐싹 AI 분석기 묶음을 만든다(dist/jimssak_ai_worker_<날짜>/ + .zip).

들어가는 것
- deploy/windows_worker/ : 설치·점검·실행·자동 시작 스크립트, 안내서, 설정 예시
- 팀 레포 ai/ (지정한 커밋, training·tests 제외) : 분석기(worker)와 AI 2 측정
- AI 1 코드 : infer.py, src/jimssak_ai1, configs/pipeline_default.yaml·taxonomy.yaml
- 모델 : AI 1 세그멘테이션·재식별 헤드(가중치 폴더의 WEIGHTS_MANIFEST.json과 SHA-256 대조),
         재식별 백본 DINOv2 캐시(Hugging Face 형식), AI 2 깊이 모델(팀 Release, SHA256SUMS 대조)
- requirements-lock.txt(시험 설치에서 뽑은 정확한 버전), MANIFEST.json(모든 파일 SHA-256)

들어가지 않는 것: 방 영상·프레임, worker.env(키), 가상환경

예)
    python make_worker_package.py --depth-dir <깊이 모델 Release 폴더> --lock
    <requirements-lock.txt>
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import subprocess
import sys
import tarfile
import zipfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "deploy" / "windows_worker"
HF_REPO = "models--timm--vit_base_patch14_dinov2.lvd142m"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def copytree(src: Path, dst: Path):
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--team-repo", type=Path, default=ROOT.parent / "jimssak_repo")
    ap.add_argument("--team-ref", default="origin/main", help="팀 레포 커밋(기본 origin/main)")
    ap.add_argument(
        "--weights-dir", type=Path, default=ROOT / "models" / "trained" / "max4_20261128"
    )
    ap.add_argument("--seg", default="B1_yolo11m-seg_occ_x4_best.pt")
    ap.add_argument("--reid", default="B2_reid_head_best.pt")
    ap.add_argument("--hf-hub", type=Path, default=Path.home() / ".cache" / "huggingface" / "hub")
    ap.add_argument(
        "--depth-dir",
        type=Path,
        required=True,
        help="팀 Release depth-anything-v2-metric-indoor-small 파일 폴더",
    )
    ap.add_argument(
        "--lock", type=Path, help="requirements-lock.txt (없으면 requirements-worker.txt로 설치)"
    )
    ap.add_argument("--out", type=Path, default=ROOT / "dist")
    ap.add_argument("--name", default=None, help="폴더 이름(기본 jimssak_ai_worker_<날짜>)")
    ap.add_argument("--no-zip", action="store_true")
    a = ap.parse_args(argv)

    name = a.name or f"jimssak_ai_worker_{datetime.now():%Y%m%d}"
    out = (a.out / name).resolve()
    if out.exists():
        print(f"이미 있습니다(덮어쓰지 않음): {out}", file=sys.stderr)
        return 2

    # 확인 먼저(실패하면 아무것도 만들지 않음)
    wm = json.loads((a.weights_dir / "WEIGHTS_MANIFEST.json").read_text(encoding="utf-8"))
    for f in (a.seg, a.reid):
        if sha256(a.weights_dir / f) != wm["files"][f]["sha256"]:
            print(f"가중치 SHA-256 불일치: {f}", file=sys.stderr)
            return 2
    sums = {}
    for line in (a.depth_dir / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        if line.strip():
            h, fn = line.split(maxsplit=1)
            sums[fn.lstrip("*")] = h
    for fn in (
        "config.json",
        "preprocessor_config.json",
        "model.safetensors",
        "LICENSE-Apache-2.0.txt",
    ):
        if sha256(a.depth_dir / fn) != sums.get(fn):
            print(f"깊이 모델 SHA-256 불일치: {fn}", file=sys.stderr)
            return 2
    hf = a.hf_hub / HF_REPO
    if not (hf / "refs" / "main").is_file():
        print(f"재식별 백본 캐시가 없습니다: {hf}", file=sys.stderr)
        return 2
    team_commit = subprocess.run(
        ["git", "-C", str(a.team_repo), "rev-parse", a.team_ref],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()

    out.mkdir(parents=True)
    for p in SRC.iterdir():
        if p.name == "__pycache__":
            continue
        (copytree(p, out / p.name) if p.is_dir() else shutil.copy2(p, out / p.name))
    if a.lock:
        shutil.copy2(a.lock, out / "requirements-lock.txt")

    # 팀 레포 ai/ (git archive → 지정 커밋 그대로)
    tar = subprocess.run(
        ["git", "-C", str(a.team_repo), "archive", "--format=tar", team_commit, "ai"],
        capture_output=True,
        check=True,
    ).stdout
    team = out / "app" / "team"
    team.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(tar)) as t:
        members = [m for m in t.getmembers() if not m.name.startswith(("ai/training", "ai/tests"))]
        t.extractall(team, members=members, filter="data")

    # AI 1
    ai1 = out / "app" / "ai1"
    ai1.mkdir(parents=True)
    shutil.copy2(ROOT / "infer.py", ai1 / "infer.py")
    copytree(ROOT / "src" / "jimssak_ai1", ai1 / "src" / "jimssak_ai1")
    (ai1 / "configs").mkdir()
    for f in ("pipeline_default.yaml", "taxonomy.yaml"):
        shutil.copy2(ROOT / "configs" / f, ai1 / "configs" / f)

    # 모델
    m = out / "models" / "ai1"
    m.mkdir(parents=True)
    shutil.copy2(a.weights_dir / a.seg, m / "B1_seg_best.pt")
    shutil.copy2(a.weights_dir / a.reid, m / "B2_reid_head_best.pt")
    shutil.copytree(hf, out / "models" / "hf" / "hub" / HF_REPO)
    dd = team / "outputs" / "depth-checkpoints" / "depth-anything-v2"
    dd.mkdir(parents=True)
    for fn in (
        "config.json",
        "preprocessor_config.json",
        "model.safetensors",
        "LICENSE-Apache-2.0.txt",
    ):
        shutil.copy2(a.depth_dir / fn, dd / fn)

    files = {}
    for p in sorted(out.rglob("*")):
        if p.is_file():
            files[p.relative_to(out).as_posix()] = {"sha256": sha256(p), "bytes": p.stat().st_size}
    manifest = {
        "package": name,
        "built_at": datetime.now().isoformat(timespec="seconds"),
        "team_repo_commit": team_commit,
        "ai1_models": {
            "seg": {
                "file": "models/ai1/B1_seg_best.pt",
                "source": f"{a.weights_dir.name}/{a.seg}",
                "sha256": wm["files"][a.seg]["sha256"],
            },
            "reid_head": {
                "file": "models/ai1/B2_reid_head_best.pt",
                "source": f"{a.weights_dir.name}/{a.reid}",
                "sha256": wm["files"][a.reid]["sha256"],
            },
            "reid_backbone": "timm/vit_base_patch14_dinov2.lvd142m",
        },
        "depth_model": "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf "
                       "(팀 Release, Apache-2.0)",
        "recognizer": "jimssak_ai1.service_recognizer:recognize",
        "files": files,
    }
    (out / "MANIFEST.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    total = sum(v["bytes"] for v in files.values())
    print(f"폴더: {out} ({len(files)}개 파일, {total / 2**20:.1f}MiB)")
    if not a.no_zip:
        z = out.with_suffix(".zip")
        with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            for p in sorted(out.rglob("*")):
                if p.is_file():
                    zf.write(p, f"{name}/{p.relative_to(out).as_posix()}")
        print(f"zip: {z} ({z.stat().st_size / 2**20:.1f}MiB, SHA-256 {sha256(z)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
