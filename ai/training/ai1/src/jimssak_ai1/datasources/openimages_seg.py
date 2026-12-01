"""Open Images V7 인스턴스 윤곽(마스크) → 짐싹 YOLO-seg 학습 보충 데이터 + 윤곽 시험 세트.

공식 자료 (2026-11-28 확인)
- 마스크 CSV/zip:
https://storage.googleapis.com/openimages/v5/{split}-annotations-object-segmentation.csv,
  .../v5/{split}-masks/{split}-masks-{0-9a-f}.zip (zip마다 ImageID 첫 글자가 같은 사진의 마스크)
- 사진: 공식 downloader.py와 같은 공개 버킷 open-images-dataset의 {split}/{ImageID}.jpg (HTTPS)
- 사진 정보(라이선스·작가·회전):
.../2018_04/{train/train-images-boxable|validation/validation-images}-with-rotation.csv
- 라이선스: 주석 CC BY 4.0(Google LLC), 사진은 CC BY 2.0으로 표기(사진별 보증 없음) → 사진별
작가·출처를
  manifest에 남긴다.

정답 품질 (공식 설명)
- 학습(train) 마스크: 전문 작업자가 분할 신경망의 출력을 클릭으로 반복 수정하는 대화형 방식(mIoU
84%).
  우리 모델의 예측이 아니라 공식 데이터셋의 사람 검수 정답이지만, 모델 보조로 만든 것임을 보고서에
  밝힌다.
  PredictedIoU(작업자 행동 기반 품질 추정값)가 min_pred_iou 미만인 마스크는 쓰지 않는다.
- 검증(validation) 마스크: 수작업 자유 칠하기(자기 일치도 mIoU 90%) → 시험 세트로 쓴다.
- 사진마다 모든 물체에 마스크가 있지 않다 → 학습에서는 '확인된 품목 없음'(라벨 누락 보정, 양성만
학습),
  시험에서는 해당 품목을 not_exhaustive로 표시(라벨 없는 예측을 오탐으로 세지 않음 → 재현율 중심
  시험).
- 회전 정보(Rotation)가 0이 아닌 사진(작가 의도와 다른 방향으로 저장됨)은 쓰지 않는다. 주석은
저장된 픽셀
  기준이라 회전하지 않은 사진·마스크끼리는 맞다.
"""

from __future__ import annotations

import csv
import random
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ..common import log, write_csv, write_json
from .download import download_file, download_many

BASE = "https://storage.googleapis.com/openimages"
IMG_BASE = "https://open-images-dataset.s3.amazonaws.com"
SEG_CSV = {s: f"{BASE}/v5/{s}-annotations-object-segmentation.csv" for s in ("train", "validation")}
INFO_CSV = {
    "train": f"{BASE}/2018_04/train/train-images-boxable-with-rotation.csv",
    "validation": f"{BASE}/2018_04/validation/validation-images-with-rotation.csv",
}
CLASS_DESC = f"{BASE}/v7/oidv7-class-descriptions.csv"


def mask_zip_url(split: str, c: str) -> str:
    return f"{BASE}/v5/{split}-masks/{split}-masks-{c}.zip"


def mask_to_polygon(mask: np.ndarray, min_area_frac: float = 2e-4, eps_frac: float = 0.002):
    """이진 마스크 → 정규화 다각형(0~1) 한 줄. 여러 조각은 Ultralytics merge_multi_segment로 한
    줄로 잇는다."""
    import cv2

    m = (mask > 0).astype(np.uint8)
    h, w = m.shape[:2]
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    keep = []
    for c in cs:
        if cv2.contourArea(c) < min_area_frac * h * w:
            continue
        c = cv2.approxPolyDP(c, eps_frac * max(h, w), True).reshape(-1, 2).astype(np.float64)
        if len(c) >= 3:
            keep.append(c)
    if not keep:
        return None
    if len(keep) > 1:
        from ultralytics.data.converter import merge_multi_segment

        merged = merge_multi_segment([k.reshape(-1).tolist() for k in keep])
        pts = np.concatenate(merged, axis=0).reshape(-1, 2)
    else:
        pts = keep[0]
    pts = pts / np.array([w, h], dtype=np.float64)
    return np.clip(pts, 0.0, 1.0)


def _read_csv(path: Path):
    with open(path, encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def _ensure(url: str, dst: Path) -> Path:
    if not (dst.is_file() and dst.stat().st_size > 0):
        log(f"  Open Images 받기: {url}")
        download_file(url, dst)
    return dst


def _mid_to_class(class_map: dict[str, list[str]], names: list[str]) -> dict[str, str]:
    out = {}
    for code, mids in class_map.items():
        if code not in names:
            raise ValueError(
                f"openimages.class_map의 품목 {code}가 학습 품목 목록에 없습니다: {names}"
            )
        for m in mids:
            if m in out:
                raise ValueError(f"Open Images 클래스 {m}가 두 품목에 매핑됨")
            out[m] = code
    return out


def _select_rows(seg_csv: Path, mid2code: dict, min_pred_iou: float, allowed_first: set | None):
    rows = defaultdict(list)
    dropped_quality = Counter()
    for r in _read_csv(seg_csv):
        if r["LabelName"] not in mid2code:
            continue
        if allowed_first and r["ImageID"][0] not in allowed_first:
            continue
        piou = (r.get("PredictedIoU") or "").strip()
        if piou and min_pred_iou > 0 and float(piou) < min_pred_iou:
            dropped_quality[mid2code[r["LabelName"]]] += 1
            continue
        rows[r["ImageID"]].append(
            {"mask": r["MaskPath"], "code": mid2code[r["LabelName"]], "mid": r["LabelName"]}
        )
    return rows, dropped_quality


def _image_info(info_csv: Path, ids: set) -> dict:
    info = {}
    for r in _read_csv(info_csv):
        if r["ImageID"] in ids:
            info[r["ImageID"]] = {
                "rotation": (r.get("Rotation") or "").strip(),
                "license": r.get("License", ""),
                "author": r.get("Author", ""),
                "author_profile": r.get("AuthorProfileURL", ""),
                "landing_url": r.get("OriginalLandingURL", ""),
                "title": r.get("Title", ""),
            }
    return info


def _rotation_ok(v: str) -> bool:
    if v in ("", "nan", "NaN"):
        return True  # 회전 정보 없음(Flickr에서 사라짐) → 저장된 픽셀 기준 주석과 일치
    try:
        return float(v) == 0.0
    except ValueError:
        return False


def _choose(rows: dict, cap: int | None, seed: int) -> list[str]:
    """드문 품목부터 사진을 고른다. 품목마다 최대 cap장(다른 품목 때문에 뽑힌 사진도 센다)."""
    by_code = defaultdict(list)
    for iid, rs in rows.items():
        for c in {r["code"] for r in rs}:
            by_code[c].append(iid)
    rng = random.Random(seed)
    chosen: list[str] = []
    got = set()
    have = Counter()
    for c in sorted(by_code, key=lambda k: len(by_code[k])):
        ids = sorted(by_code[c])
        rng.shuffle(ids)
        for iid in ids:
            if cap and have[c] >= cap:
                break
            if iid in got:
                continue
            got.add(iid)
            chosen.append(iid)
            for cc in {r["code"] for r in rows[iid]}:
                have[cc] += 1
    return chosen


def build_openimages_split(
    *,
    split: str,
    cache: Path,
    out: Path,
    out_split: str,
    names: list[str],
    class_map: dict[str, list[str]],
    cfg: dict,
    seed: int = 0,
) -> dict:
    """split(train|validation)의 마스크로 out/images/<out_split>, out/labels/<out_split>를
    만든다."""
    import cv2

    cache = Path(cache) / "openimages"
    mid2code = _mid_to_class(class_map, names)
    cls_index = {c: i for i, c in enumerate(names)}
    first = set(cfg.get("zip_suffixes") or [])  # 점검용: 일부 zip만 (예: ['f'])
    seg_csv = _ensure(SEG_CSV[split], cache / f"{split}-annotations-object-segmentation.csv")
    rows, dropped_q = _select_rows(
        seg_csv,
        mid2code,
        float(cfg.get("min_pred_iou", 0.0)) if split == "train" else 0.0,
        first or None,
    )
    info_csv = _ensure(INFO_CSV[split], cache / Path(INFO_CSV[split]).name)
    info = _image_info(info_csv, set(rows))
    rot_bad = [i for i in rows if i in info and not _rotation_ok(info[i]["rotation"])]
    no_info = [i for i in rows if i not in info]
    for i in rot_bad + no_info:
        rows.pop(i, None)
    cap = (
        cfg.get("max_images_per_class")
        if split == "train"
        else cfg.get("test_max_images_per_class")
    )
    chosen = _choose(rows, cap, seed)
    log(
        f"  Open Images {split}: 후보 사진 {len(rows) + len(rot_bad) + len(no_info)} → 회전 "
        f"제외 {len(rot_bad)}, "
        f"정보 없음 제외 {len(no_info)} → 선택 {len(chosen)}"
    )
    # 사진 받기
    img_cache = cache / f"images_{split}"
    items = [(f"{IMG_BASE}/{split}/{i}.jpg", img_cache / f"{i}.jpg") for i in chosen]
    dl = download_many(
        items, workers=int(cfg.get("download_workers", 16)), desc=f"openimages {split}"
    )
    # 마스크 zip 받기(필요한 첫 글자만)
    need = sorted({i[0] for i in chosen})
    zips = {}
    for ch in need:
        zips[ch] = zipfile.ZipFile(
            _ensure(mask_zip_url(split, ch), cache / f"{split}-masks-{ch}.zip")
        )
    (out / "images" / out_split).mkdir(parents=True, exist_ok=True)
    (out / "labels" / out_split).mkdir(parents=True, exist_ok=True)
    manifest, meta = [], {}
    inst = Counter()
    n_img = 0
    skipped = Counter()
    for iid in chosen:
        src = img_cache / f"{iid}.jpg"
        if not (src.is_file() and src.stat().st_size > 0):
            skipped["image_download_failed"] += 1
            continue
        lines, codes = [], []
        for r in rows[iid]:
            try:
                buf = zips[iid[0]].read(r["mask"])
            except KeyError:
                skipped["mask_missing_in_zip"] += 1
                continue
            mk = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_GRAYSCALE)
            if mk is None:
                skipped["mask_decode_failed"] += 1
                continue
            poly = mask_to_polygon(mk, float(cfg.get("min_area_frac", 2e-4)))
            if poly is None:
                skipped["mask_too_small"] += 1
                continue
            lines.append(
                f"{cls_index[r['code']]} " + " ".join(f"{v:.6f}" for v in poly.reshape(-1))
            )
            codes.append(r["code"])
        if not lines:
            skipped["no_usable_mask"] += 1
            continue
        name = f"oi_{iid}.jpg"
        dst = out / "images" / out_split / name
        if not dst.exists():
            try:
                dst.hardlink_to(src)
            except OSError:
                import shutil

                shutil.copy2(src, dst)
        (out / "labels" / out_split / f"oi_{iid}.txt").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )
        n_img += 1
        inst.update(codes)
        pos = sorted(set(codes))
        meta[name] = {"pos": pos, "neg": [], "not_exhaustive": pos}
        inf = info.get(iid, {})
        manifest.append(
            {
                "file": name,
                "openimages_id": iid,
                "split": split,
                "classes": ";".join(pos),
                "n_masks": len(lines),
                "license": inf.get("license", ""),
                "author": inf.get("author", ""),
                "author_profile": inf.get("author_profile", ""),
                "landing_url": inf.get("landing_url", ""),
                "title": inf.get("title", ""),
            }
        )
    for z in zips.values():
        z.close()
    if manifest:
        write_csv(out / f"openimages_{out_split}_manifest.csv", manifest, list(manifest[0].keys()))
    stats = {
        "source": f"Open Images V7 {split} instance segmentation",
        "mask_quality": (
            "train: 대화형 분할(작업자가 신경망 출력을 클릭으로 수정, 공식 mIoU 84%)"
            if split == "train"
            else "validation: 수작업 자유 칠하기(공식 자기 일치도 mIoU 90%)"
        ),
        "class_map": class_map,
        "images": n_img,
        "instances_by_class": dict(inst),
        "dropped_low_predicted_iou_masks": dict(dropped_q),
        "excluded_rotated_images": len(rot_bad),
        "excluded_no_image_info": len(no_info),
        "skipped": dict(skipped),
        "image_download": dl,
        "mask_zips_used": need,
        "zip_suffixes_limit": sorted(first) or None,
        "max_images_per_class": cap,
        "license": (
            "주석 CC BY 4.0(Google LLC) / 사진 CC BY 2.0 표기(사진별 보증 없음, 작가·출처는 "
            "manifest)"
        ),
    }
    return {"stats": stats, "meta": meta, "files": [m["file"] for m in manifest]}


def build_openimages_test(
    *, cache: Path, out: Path, names: list[str], class_map: dict, cfg: dict, seed: int = 0
) -> dict:
    """Open Images validation 수작업 마스크 → 재현율 중심 윤곽 시험 세트(oi_test)."""
    import yaml

    r = build_openimages_split(
        split="validation",
        cache=cache,
        out=out,
        out_split="test",
        names=names,
        class_map=class_map,
        cfg=cfg,
        seed=seed,
    )
    write_json(out / "test_federated_meta.json", r["meta"])
    (out / "data.yaml").write_text(
        yaml.safe_dump(
            {
                "path": str(out.resolve()),
                "train": "images/test",
                "val": "images/test",
                "test": "images/test",
                "names": dict(enumerate(names)),
            },
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    st = {
        **r["stats"],
        "eval_rule": (
            "사진에 마스크가 있는 품목만 채점, 그 품목도 not_exhaustive(라벨 없는 예측은 "
            "오탐으로 세지 않음) → 재현율 중심"
        ),
    }
    write_json(out / "openimages_test_stats.json", st)
    return st
