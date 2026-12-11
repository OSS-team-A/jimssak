"""학습·시험 데이터 폴더에서 사진 없이 '사진 목록 + 라벨 + 설명 파일'만 뽑아 압축한다.

공개 레포에 데이터셋을 다시 만드는 방법을 올리기 위한 도구다. 사진(.jpg/.png)은 넣지 않는다.
- images.csv : 폴더(component)·분할(split)·파일 이름·원본 출처(coco/openimages/...)
               ·원본 ID·변형(rfs·occ)
- labels/    : YOLO 라벨(.txt) 그대로
- meta/      : 각 폴더의 data.yaml, *_stats.json, *meta.json, *manifest.csv 등 작은 설명 파일
- summary.json : 폴더·분할·출처별 개수, 뺀 파일 수

직접 라벨(파일 이름이 own_ 로 시작)은 목록·라벨 모두 넣지 않고 개수만 센다
(개인 방 사진이 섞여 있음).
표준 라이브러리만 쓴다. 폴더 링크(심볼릭 링크)를 따라간다.

예:
  python -u data_tools/export_dataset_manifest.py \
      --dataset-dir data/datasets/max6_78e6c158 --out outputs/dataset_manifest_max6
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import tarfile
from collections import Counter
from pathlib import Path

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
META_PATTERNS = (
    re.compile(r"^data.*\.ya?ml$"),
    re.compile(r".*(stats|meta|manifest|availability|fed_valid).*\.(json|csv)$"),
)
SKIP_DIRS = {"_raw"}
PRIVATE_PREFIX = "own_"
COCO_RE = re.compile(r"^(\d{12})(.*)$")
# 파일 이름으로 출처를 알 수 없을 때 폴더 이름으로 정한다
# (abo는 images/<ID 앞 2글자>/ 구조라 split 칸에 그 2글자가 들어감)
COMPONENT_SOURCE = {
    "abo": "abo",
    "crackseg": "crackseg",
    "homeobjects": "homeobjects",
    "wood_damage": "vsb_wood",
    "wood_damage_abo": "vsb_wood",
}


def classify(stem: str) -> tuple[str, str, str]:
    """파일 이름(확장자 없음) → (출처, 원본 ID, 변형). 변형은 _rfs1·_occ 같은 꼬리."""
    m = COCO_RE.match(stem)
    if m:
        return "coco", str(int(m.group(1))), m.group(2).lstrip("_")
    if stem.startswith("oi_"):
        rest = stem[3:]
        sid, _, var = rest.partition("_")
        return "openimages", sid, var
    if stem.startswith("ho_"):
        return "homeobjects", stem[3:], ""
    if stem.startswith("abo_"):
        return "abo", stem[4:], ""
    if stem.startswith("cw_"):
        return "coated_wood", stem[3:], ""
    return "other", stem, ""


def is_meta(name: str) -> bool:
    return any(p.match(name) for p in META_PATTERNS)


def scan(dataset_dir: Path):
    """(component, split, 파일 경로) 사진과 라벨, 메타 파일을 모은다."""
    images: list[tuple[str, str, Path]] = []
    labels: dict[tuple[str, str, str], Path] = {}
    metas: list[tuple[str, Path]] = []
    for comp_path in sorted(p for p in dataset_dir.iterdir() if p.is_dir()):
        comp = comp_path.name
        if comp in SKIP_DIRS:
            continue
        for root, dirs, files in os.walk(comp_path, followlinks=True):
            dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
            rel = Path(root).relative_to(comp_path).parts
            for f in sorted(files):
                p = Path(root) / f
                ext = p.suffix.lower()
                if not rel:
                    if is_meta(f):
                        metas.append((comp, p))
                    continue
                split = rel[1] if len(rel) >= 2 else ""
                if rel[0] == "images" and ext in IMAGE_EXT:
                    images.append((comp, split, p))
                elif rel[0] == "labels" and ext == ".txt":
                    labels[(comp, split, p.stem)] = p
    return images, labels, metas


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--dataset-dir",
        required=True,
        type=Path,
        help="전처리 폴더 (예: data/datasets/max6_78e6c158)",
    )
    ap.add_argument(
        "--out", required=True, type=Path, help="결과 폴더 (없어야 함). 옆에 <이름>.tar.gz도 만든다"
    )
    args = ap.parse_args(argv)

    src: Path = args.dataset_dir
    out: Path = args.out
    if not src.is_dir():
        print(f"[오류] 데이터 폴더가 없습니다: {src}", file=sys.stderr)
        return 2
    tar_path = out.parent / f"{out.name}.tar.gz"
    if out.exists() or tar_path.exists():
        print(f"[오류] 결과가 이미 있습니다(덮어쓰지 않음): {out} 또는 {tar_path}", file=sys.stderr)
        return 2

    broken = sorted(p.name for p in src.iterdir() if p.is_symlink() and not p.exists())
    if broken:
        print(
            f"[오류] 깨진 폴더 링크가 있습니다(원본 폴더가 지워졌거나 옮겨짐): {broken}",
            file=sys.stderr,
        )
        return 1
    comps = sorted(p.name for p in src.iterdir() if p.is_dir() and p.name not in SKIP_DIRS)
    print(f"[1/3] 폴더 훑는 중: {src} ({len(comps)}개: {', '.join(comps)})", flush=True)
    images, labels, metas = scan(src)
    if not images:
        print(f"[오류] images/<split>/ 아래 사진을 하나도 찾지 못했습니다: {src}", file=sys.stderr)
        return 1

    out.mkdir(parents=True)
    counts: Counter = Counter()
    private: Counter = Counter()
    n_label_files = 0
    print(f"[2/3] 사진 {len(images):,}장 목록·라벨 쓰는 중", flush=True)
    with open(out / "images.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["component", "split", "file", "source", "source_id", "variant", "label_lines"])
        for comp, split, p in images:
            stem = p.stem
            if stem.startswith(PRIVATE_PREFIX):
                private[f"{comp}/{split}"] += 1
                continue
            source, sid, var = classify(stem)
            if source == "other":
                source = COMPONENT_SOURCE.get(comp.split("_x")[0], comp)
            lab = labels.get((comp, split, stem))
            n_lines = ""
            if lab is not None:
                text = lab.read_text(encoding="utf-8")
                n_lines = str(sum(1 for line in text.splitlines() if line.strip()))
                dst = out / "labels" / comp / split / f"{stem}.txt"
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_text(text, encoding="utf-8")
                n_label_files += 1
            w.writerow([comp, split, p.name, source, sid, var, n_lines])
            counts[(comp, split, source)] += 1

    for comp, p in metas:
        dst = out / "meta" / comp / p.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(p.read_bytes())

    summary = {
        "dataset_dir_name": src.resolve().name,
        "components": comps,
        "images_listed": sum(counts.values()),
        "label_files": n_label_files,
        "meta_files": len(metas),
        "by_component_split_source": {f"{c}/{s}/{o}": n for (c, s, o), n in sorted(counts.items())},
        "private_own_labels_excluded": dict(sorted(private.items())),
        "note": (
            "사진 파일은 넣지 않음. own_ 로 시작하는 직접 라벨은 "
            "목록·라벨 모두 제외하고 개수만 기록"
        ),
    }
    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    print(f"[3/3] 압축 중: {tar_path}", flush=True)
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(out, arcname=out.name)
    size_mb = tar_path.stat().st_size / 1e6
    print(
        f"완료: 목록 {summary['images_listed']:,}장, 라벨 {n_label_files:,}개, "
        f"설명 파일 {len(metas)}개, "
        f"직접 라벨 제외 {sum(private.values()):,}장 → {tar_path} ({size_mb:.1f} MB)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
