"""목재 표면 손상(구멍·기포·균열·긁힘) 탐지 데이터 만들기 — 박스 라벨(YOLO detect).

출처 2개 (둘 다 CC BY 4.0, 인증 없이 다운로드):
1) 수성 도장 목재 제품 표면 결함 (Zenodo 15679291, OriginalDataset.zip) — 600×600, 클래스
hole/blister/crack/scratch.
   같은 레코드의 증강 zip(밝기·방향 변화 등)은 원본에서 만든 사본이라 섞으면 테스트 누수 → 쓰지
   않는다.
2) VSB 원목 판재 결함 (Kodytek et al. 2022, HF 미러 iluvvatar/wood_surface_defects, parquet) —
2800×1024.
   손상으로 볼 수 있는 클래스만 사용: Crack → crack, Knot_missing(옹이 빠진 구멍) → hole.
   옹이·송진·변색 등 나무 고유 무늬는 '손상 아님'(라벨 없음 = 배경)으로 둔다.
   knot_with_crack은 박스가 균열이 아니라 옹이 전체를 감싸 애매하므로 그 박스가 걸친 조각은 버린다.
   얇은 균열이 축소로 사라지지 않게 1024×1024 조각 3개(겹침 있음)로 잘라 원본 해상도를 유지한다.

분할: 도장 목재는 이미지 단위, VSB는 원본 사진 단위(같은 사진의 조각은 같은 분할)로 나눈다.
테스트는 출처별로 따로 둔다(images/test_coated, images/test_vsb) — 도메인별 성능을 섞지 않기 위해.

도메인 한계: 도장 목재 '패널'과 제재 '원목 판재' 클로즈업이다. 완성 가구를 방에서 찍은 영상과
거리·조명이 다르다.
"""

from __future__ import annotations

import io
import random
import zipfile
from pathlib import Path

import numpy as np

from ..common import log, write_json

CLASSES = ["hole", "blister", "crack", "scratch"]
VSB_MAP = {"Crack": "crack", "Knot_missing": "hole"}
VSB_AMBIGUOUS = {"knot_with_crack"}
TILE = 1024


def _split_of(key: str, fr: list[float], seed: int) -> str:
    r = random.Random(f"{seed}:{key}").random()
    return "train" if r < fr[0] else ("val" if r < fr[0] + fr[1] else "test")


def _write(out: Path, split: str, name: str, jpg: bytes, lines: list[str]):
    (out / "images" / split).mkdir(parents=True, exist_ok=True)
    (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    (out / "images" / split / name).write_bytes(jpg)
    (out / "labels" / split / (Path(name).stem + ".txt")).write_text(
        "".join(x + "\n" for x in lines), encoding="utf-8"
    )


def build_coated(zpath: Path, out: Path, fr: list[float], seed: int) -> dict:
    z = zipfile.ZipFile(zpath)
    names = z.namelist()
    cls_file = next(n for n in names if n.endswith("classes.txt"))
    src_cls = [x.strip() for x in z.read(cls_file).decode("utf-8").splitlines() if x.strip()]
    remap = {i: CLASSES.index(c) for i, c in enumerate(src_cls)}
    stats = {
        "train": 0,
        "val": 0,
        "test": 0,
        "boxes": {c: 0 for c in CLASSES},
        "source_classes": src_cls,
    }
    for n in sorted(names):
        if not n.lower().endswith(".jpg") or "/Images/" not in n:
            continue
        stem = Path(n).stem
        ln = n.replace("/Images/", "/Labels/").rsplit(".", 1)[0] + ".txt"
        lines = []
        if ln in names:
            for t in z.read(ln).decode("utf-8").split("\n"):
                t = t.split()
                if len(t) == 5:
                    k = remap[int(t[0])]
                    lines.append(" ".join([str(k), *t[1:]]))
                    stats["boxes"][CLASSES[k]] += 1
        sp = _split_of(stem, fr, seed)
        split = "test_coated" if sp == "test" else sp
        _write(out, split, f"cw_{stem}.jpg", z.read(n), lines)
        stats[sp] += 1
    return stats


def _tile_boxes(objs, x0, w, h):
    """원본(정규화 cx,cy,w,h) 박스를 조각 좌표로. 박스 면적 50% 이상이 조각 안에 있을 때만 포함."""
    lines, ambiguous = [], False
    for o in objs:
        cx, cy, bw, bh = o["bb"]
        X1, Y1, X2, Y2 = (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h
        ix1, ix2 = max(X1, x0), min(X2, x0 + TILE)
        iy1, iy2 = max(Y1, 0), min(Y2, min(h, TILE))
        if ix2 <= ix1 or iy2 <= iy1:
            continue
        inside = (ix2 - ix1) * (iy2 - iy1) / max(1e-6, (X2 - X1) * (Y2 - Y1))
        if o["label"] in VSB_AMBIGUOUS:
            ambiguous = True
            continue
        if o["label"] not in VSB_MAP:
            continue
        if inside < 0.5:
            ambiguous = True  # 손상이 조각 경계에 크게 걸침 → 라벨이 애매해 버림
            continue
        k = CLASSES.index(VSB_MAP[o["label"]])
        th = min(h, TILE)
        lines.append(
            f"{k} {((ix1 + ix2) / 2 - x0) / TILE:.6f} {(iy1 + iy2) / 2 / th:.6f} "
            f"{(ix2 - ix1) / TILE:.6f} {(iy2 - iy1) / th:.6f}"
        )
    return lines, ambiguous


def build_vsb(
    shards: list[Path],
    out: Path,
    fr: list[float],
    seed: int,
    neg_keep: float,
    max_images: int | None = None,
) -> dict:
    """neg_keep: 손상 없는 조각(옹이·무늬만)을 '손상 아님' 예시로 남길 확률 (메모리 없이 바로
    기록)."""
    import cv2
    import pyarrow.parquet as pq

    rng = random.Random(seed)
    stats = {
        "source_images": 0,
        "tiles_pos": {"train": 0, "val": 0, "test": 0},
        "tiles_neg": {"train": 0, "val": 0, "test": 0},
        "tiles_dropped_ambiguous": 0,
        "boxes": {c: 0 for c in CLASSES},
    }
    for sp in shards:
        f = pq.ParquetFile(sp)
        for b in f.iter_batches(batch_size=64):
            if max_images and stats["source_images"] >= max_images:
                break
            for r in b.to_pylist():
                stats["source_images"] += 1
                img = cv2.imdecode(np.frombuffer(r["image"]["bytes"], np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    continue
                h, w = img.shape[:2]
                split = _split_of(f"vsb{r['id']}", fr, seed)
                xs = (
                    [0]
                    if w <= TILE
                    else list(np.linspace(0, w - TILE, int(np.ceil(w / TILE))).astype(int))
                )
                for x0 in xs:
                    lines, amb = _tile_boxes(r["objects"] or [], int(x0), w, h)
                    if amb:
                        stats["tiles_dropped_ambiguous"] += 1
                        continue
                    tile = img[: min(h, TILE), x0 : x0 + TILE]
                    name = f"vsb_{r['id']}_{x0}.jpg"
                    if lines:
                        ok, buf = cv2.imencode(".jpg", tile, [cv2.IMWRITE_JPEG_QUALITY, 93])
                        _write(
                            out,
                            "test_vsb" if split == "test" else split,
                            name,
                            buf.tobytes(),
                            lines,
                        )
                        stats["tiles_pos"][split] += 1
                        for ln in lines:
                            stats["boxes"][CLASSES[int(ln.split()[0])]] += 1
                    elif rng.random() < neg_keep:
                        ok, buf = cv2.imencode(".jpg", tile, [cv2.IMWRITE_JPEG_QUALITY, 93])
                        _write(
                            out, "test_vsb" if split == "test" else split, name, buf.tobytes(), []
                        )
                        stats["tiles_neg"][split] += 1
    stats["negative_keep_prob"] = neg_keep
    return stats


def build_wood_damage(
    *, coated_zip: Path | None, vsb_shards: list[Path], out: Path, cfg: dict
) -> dict:
    import yaml

    fr = cfg.get("split", [0.7, 0.15, 0.15])
    seed = cfg.get("seed", 0)
    stats = {"classes": CLASSES, "split_fractions": fr}
    if coated_zip:
        stats["coated_wood"] = build_coated(coated_zip, out, fr, seed)
    if vsb_shards:
        stats["vsb_wood"] = build_vsb(
            vsb_shards,
            out,
            fr,
            seed,
            cfg.get("vsb_negative_keep_prob", 0.05),
            cfg.get("vsb_max_images"),
        )
        stats["vsb_wood"]["shards"] = [p.name for p in vsb_shards]
    data = {
        "path": str(out.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": dict(enumerate(CLASSES)),
    }
    for t in ("test_coated", "test_vsb"):
        if (out / "images" / t).is_dir():
            data[t] = f"images/{t}"
    (out / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    stats["images_per_split"] = {
        p.name: len(list(p.glob("*"))) for p in sorted((out / "images").glob("*")) if p.is_dir()
    }
    stats["rules"] = {
        "vsb_class_map": VSB_MAP,
        "vsb_dropped": "knot_with_crack 포함 조각, 손상 박스가 조각 경계에 절반 이상 잘린 조각",
        "vsb_background": (
            "Live_Knot·Dead_Knot·resin·Marrow·Quartzity·Blue_Stain·overgrown = 손상 아님(배경)"
        ),
        "coated_augmented_zips": "사용 안 함(원본에서 만든 사본 → 테스트 누수)",
    }
    write_json(out / "dataset_stats.json", stats)
    log(f"  목재 손상 데이터: {stats['images_per_split']}")
    return stats


FURNITURE_TYPES = {
    "CHAIR",
    "SOFA",
    "TABLE",
    "CABINET",
    "DESK",
    "DRESSER",
    "SHELF",
    "BED",
    "OTTOMAN",
    "STOOL_SEATING",
    "BOOKCASE",
    "HOME_FURNITURE_AND_DECOR",
}


def add_abo_negatives(
    *, base: Path, out: Path, abo_root: Path, counts: dict, seed: int = 0
) -> dict:
    """목재 손상 데이터(base)에 ABO 가구 상품 사진을 '손상 없음'(빈 라벨) 예시로 더한 새 데이터를
    만든다.
    - 학습·검증: ABO train/val 분할 상품 사진을 손상 없는 배경 예시로 추가 → 정상 가구를 손상으로
    잡는 오경보를 줄인다.
    - 테스트(test_abo_normal): ABO test 분할 상품(학습에 쓴 상품과 그룹 단위로 분리) 사진 → 사진
    단위 오경보율 측정.
    가정: ABO는 판매용 상품 사진이라 손상이 없다고 본다(사람이 한 장씩 확인한 것은 아님).
    base 폴더는 건드리지 않고 하드링크(실패하면 복사)로 out을 만든다."""
    import csv
    import shutil

    import yaml

    def link(src: Path, dst: Path):
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            return
        try:
            dst.hardlink_to(src)
        except OSError:
            shutil.copy2(src, dst)

    data = yaml.safe_load((base / "data.yaml").read_text(encoding="utf-8"))
    for d in ("images", "labels"):
        for sp in sorted((base / d).glob("*")):
            if sp.is_dir():
                for f in sorted(sp.glob("*")):
                    link(f, out / d / sp.name / f.name)
    with open(abo_root / "abo_manifest.csv", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r.get("product_type") in FURNITURE_TYPES]
    rng = random.Random(seed)
    added = {}
    for split, dst_split in (("train", "train"), ("val", "val"), ("test", "test_abo_normal")):
        pool = sorted((r for r in rows if r["split"] == split), key=lambda r: r["path"])
        # 상품당 한 장만 (같은 상품의 비슷한 사진이 몰리지 않게)
        one = {}
        for r in pool:
            one.setdefault(r["item_id"], r)
        pick = list(one.values())
        rng.shuffle(pick)
        pick = pick[: int(counts.get(split, 0))]
        for r in pick:
            src = abo_root / r["path"]
            name = f"abo_{Path(r['path']).stem}{Path(r['path']).suffix.lower() or '.jpg'}"
            link(src, out / "images" / dst_split / name)
            lp = out / "labels" / dst_split / (Path(name).stem + ".txt")
            lp.parent.mkdir(parents=True, exist_ok=True)
            lp.write_text("", encoding="utf-8")
        added[dst_split] = len(pick)
    data["path"] = str(out.resolve())
    if added.get("test_abo_normal"):
        data["test_abo_normal"] = "images/test_abo_normal"
    (out / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    stats = {
        "base": str(base),
        "abo_negatives_added": added,
        "product_types": sorted(FURNITURE_TYPES),
        "rule": "ABO 분할(train/val/test)을 그대로 따름, 상품당 1장, 빈 라벨 = 손상 없음",
        "assumption": "ABO 판매용 상품 사진은 손상이 없다고 가정(사람이 한 장씩 확인하지 않음)",
        "images_per_split": {
            q.name: len(list(q.glob("*"))) for q in sorted((out / "images").glob("*")) if q.is_dir()
        },
    }
    write_json(out / "dataset_stats.json", stats)
    log(f"  목재 손상 + 정상 가구(ABO) 데이터: 추가 {added}")
    return stats


def check_vsb_bytes(p: Path) -> bool:
    """parquet 꼬리 매직(PAR1) 확인 (빠른 손상 검사)."""
    with open(p, "rb") as f:
        f.seek(-4, io.SEEK_END)
        return f.read(4) == b"PAR1"
