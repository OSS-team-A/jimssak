#!/usr/bin/env python
"""서버 담당자에게 넘길 프로젝트 압축(dist/jimssak_project.tar.gz) 생성.

포함: 코드·설정·스크립트·문서·템플릿·입력 영상(data/input_videos),
GPU 담당자가 보낸 max 최종 가중치 8개(models/trained/max_20261126)와 max3 최종 가중치 5개
(models/trained/max3_20261127, max4 비교에 4개 사용)와 max4 최종 가중치 5개
(models/trained/max4_20261128, max5 비교·재식별 시작점)와 직접 라벨 사진(data/own_labels)과
CPU 추론 참고 코드(cpu_adapter/).
제외: 가상환경, 다운로드 캐시·데이터셋, 사전학습 가중치(서버에서 자동 다운로드), 실행 결과, 로그,
개인 검수표 사본.
압축 안 최상위 폴더 이름은 jimssak/ (서버에서 ~/workspace 에 풀면 ~/workspace/jimssak).
"""

import hashlib
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXCLUDE_DIRS = {
    ".venv",
    ".cache",
    "outputs",
    "logs",
    "runs",
    "evaluations",
    "weights",
    "dist",
    "__pycache__",
    ".git",
    ".pytest_cache",
    ".claude",
    "results_from_server",
    ".ruff_cache",
}
# GPU 담당자가 보낸 max 최종 가중치 8개 (SHA256은 같은 폴더 WEIGHTS_MANIFEST.json)
KEEP_WEIGHTS_DIR = (
    "models/trained/max_20261126/",
    "models/trained/max3_20261127/",
    "models/trained/max4_20261128/",
)
# 라벨 초안·검토 작업 폴더는 서버에 필요 없음(학습에는 data/own_labels만 씀)
EXCLUDE_SUB = {
    ("data", "cache"),
    ("data", "datasets"),
    ("models", "pretrained"),
    ("data", "label_drafts"),
}
EXCLUDE_FILES = {"logs_smoke_local.txt"}
# data/input_videos에서는 프로필(configs/profiles/*.yaml)의 input_video로 적힌 영상만 보낸다.
# 직접 라벨에 쓴 영상 원본(검수한 프레임만 data/own_labels로 감)과 서비스 경로 평가에만 쓴 방 영상은
# 서버에 보내지 않는다.
PROFILE_VIDEOS = {
    line.split(":", 1)[1].strip().replace("\\", "/").rsplit("/", 1)[-1]
    for prof in (ROOT / "configs" / "profiles").glob("*.yaml")
    for line in prof.read_text(encoding="utf-8").splitlines()
    if line.startswith("input_video:")
}
EXCLUDE_PREFIX = ("annotations/match_review_B0_local_cpu_",)


def keep(rel: Path) -> bool:
    if rel.as_posix().startswith(KEEP_WEIGHTS_DIR) and rel.suffix == ".pt":
        return True
    parts = rel.parts
    # .venv_labelme 등 다른 가상환경 폴더도 제외
    if any(p in EXCLUDE_DIRS or p.startswith(".venv") for p in parts):
        return False
    if len(parts) >= 2 and (parts[0], parts[1]) in EXCLUDE_SUB:
        return False
    if rel.parts[:2] == ("data", "input_videos") and rel.name not in PROFILE_VIDEOS:
        return False
    if rel.name in EXCLUDE_FILES or rel.as_posix().startswith(EXCLUDE_PREFIX):
        return False
    if rel.suffix in {
        ".pt",
        ".pth",
        ".npz",
        ".pyc",
        ".tgz",
        ".part",
    } or rel.name.endswith(".tar.gz"):
        return False
    return True


def main():
    out = ROOT / "dist" / "jimssak_project.tar.gz"
    out.parent.mkdir(exist_ok=True)
    files = sorted(
        p for p in ROOT.rglob("*") if p.is_file() and keep(p.relative_to(ROOT))
    )
    with tarfile.open(out, "w:gz") as t:
        for p in files:
            rel = p.relative_to(ROOT)
            ti = t.gettarinfo(str(p), arcname=f"jimssak/{rel.as_posix()}")
            if rel.suffix == ".sh":
                ti.mode = 0o755
            with open(p, "rb") as f:
                t.addfile(ti, f)
    h = hashlib.sha256(out.read_bytes()).hexdigest()
    print(
        f"{out}  {out.stat().st_size / 2**20:.1f} MiB  파일 {len(files)}개  sha256 {h}"
    )
    vid = [f for f in files if f.suffix.lower() == ".mp4"]
    print("포함된 영상:", [str(v.relative_to(ROOT)) for v in vid])


if __name__ == "__main__":
    main()
