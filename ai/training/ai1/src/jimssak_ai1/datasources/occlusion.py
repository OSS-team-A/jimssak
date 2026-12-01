"""천(이불·옷·커버)으로 가려진 가구 학습용 합성 가림 데이터.

학습 사진의 가구 일부(25~60%)를 절차적으로 만든 천 무늬로 덮고, 정답은 가리기 전의 전체 윤곽을
그대로 둔다.
→ 모델이 천 아래 가구의 전체 모양(amodal mask)까지 예측하도록 학습한다(AI 2 크기 측정에 유리).
평가용으로 테스트 사진 전체를 같은 방식으로 가린 '가림 테스트'도 만든다(정답 = 원래 전체 윤곽).

한계: 합성 천이므로 실제 이불·옷의 주름·질감·그림자와 다르다. 실제 가림 상황 성능은 별도 검증이
필요하다.

max3 추가 (설정이 없으면 max와 똑같이 동작)
- 실제 물체 가림막(occluder bank): LVIS 학습 분할 사진에서 이불·수건·옷·쿠션·커튼 등 천 종류 물체를
마스크대로
  오려 낸다. 가릴 때 일정 비율(real_prob)로 합성 천 대신 이 실제 물체를 붙인다.
  근거: Ghiasi et al., "Simple Copy-Paste is a Strong Data Augmentation Method for Instance
  Segmentation", CVPR 2021 (arXiv 2012.07177). 학습 사진에서만 오려 내므로 테스트 누수 없음.
- 드문 품목 반복(Repeat Factor Sampling): 품목 c가 들어 있는 학습 사진 비율 f_c로 r_c = max(1,
sqrt(t/f_c)),
  사진의 반복 계수 r = 그 사진 속 품목 r_c의 최댓값. 평균 r-1장만큼 사본(하드링크)을 더한다(상한
  max_repeat).
  근거: Gupta et al., "LVIS: A Dataset for Large Vocabulary Instance Segmentation", CVPR 2019
  (arXiv 1908.03195).
- 실제 물체 가림 테스트: 테스트 사진의 큰 물체를 실제 물체 가림막으로 덮은 별도 평가 세트(정답 =
전체 윤곽).
"""

from __future__ import annotations

import json
import math
import random
import shutil
from pathlib import Path

import cv2
import numpy as np

from ..common import imread, imwrite, log, write_json

PALETTE = [
    (200, 200, 205),
    (235, 235, 230),
    (120, 125, 135),
    (60, 70, 110),
    (170, 150, 120),
    (140, 160, 190),
    (90, 110, 90),
    (200, 170, 170),
    (40, 40, 45),
    (210, 190, 150),
]


def cloth_texture(h: int, w: int, rng: random.Random) -> np.ndarray:
    """주름 음영과 무늬가 있는 천 텍스처 (BGR uint8)."""
    base = np.array(rng.choice(PALETTE), np.float32)[::-1]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    shade = np.ones((h, w), np.float32)
    for _ in range(rng.randint(2, 4)):
        ang = rng.uniform(0, math.pi)
        freq = rng.uniform(0.01, 0.05)
        phase = rng.uniform(0, 2 * math.pi)
        shade += rng.uniform(0.05, 0.15) * np.sin(
            (xx * math.cos(ang) + yy * math.sin(ang)) * freq * 2 * math.pi + phase
        )
    tex = base[None, None, :] * shade[..., None]
    p = rng.random()
    if p < 0.25:  # 줄무늬
        period = rng.randint(8, 30)
        ang = rng.uniform(0, math.pi)
        stripe = (((xx * math.cos(ang) + yy * math.sin(ang)) // period) % 2).astype(np.float32)
        alt = np.array(rng.choice(PALETTE), np.float32)[::-1]
        tex = tex * (1 - 0.5 * stripe[..., None]) + alt * shade[..., None] * 0.5 * stripe[..., None]
    elif p < 0.4:  # 체크
        s = rng.randint(10, 35)
        chk = (((xx // s) + (yy // s)) % 2).astype(np.float32)
        tex = tex * (1 - 0.25 * chk[..., None])
    tex += np.random.default_rng(rng.randint(0, 10**6)).normal(0, 4, tex.shape).astype(np.float32)
    return np.clip(tex, 0, 255).astype(np.uint8)


def blob(h: int, w: int, cx: float, cy: float, r: float, rng: random.Random) -> np.ndarray:
    """불규칙한 천 모양 마스크 (bool)."""
    n = rng.randint(10, 18)
    pts = []
    for k in range(n):
        a = 2 * math.pi * k / n + rng.uniform(-0.2, 0.2)
        rr = r * rng.uniform(0.6, 1.35)
        pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a) * rng.uniform(0.7, 1.3)))
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [np.array(pts, np.int32)], 1)
    m = cv2.GaussianBlur(m.astype(np.float32), (0, 0), max(1.0, r / 12)) > 0.5
    return m


# LVIS v1 카테고리 이름(name 또는 synonyms)과 정확히 같을 때만 쓴다. 없는 이름은 무시하고, 실제로
# 찾은
# 카테고리는 occluder_bank/bank_stats.json에 기록한다.
CLOTH_NAMES = {
    "blanket",
    "quilt",
    "bedspread",
    "duvet",
    "comforter",
    "towel",
    "bath_towel",
    "beach_towel",
    "dish_towel",
    "pillow",
    "cushion",
    "curtain",
    "shower_curtain",
    "tablecloth",
    "jacket",
    "coat",
    "shirt",
    "polo_shirt",
    "t-shirt",
    "sweater",
    "sweatshirt",
    "jean",
    "trousers",
    "dress",
    "bathrobe",
    "robe",
    "scarf",
    "apron",
    "skirt",
    "vest",
    "raincoat",
    "parka",
    "short_pants",
}


def _poly_mask(seg, h: int, w: int) -> np.ndarray:
    m = np.zeros((h, w), np.uint8)
    for poly in seg if isinstance(seg, list) else []:
        pts = np.array(poly, np.float32).reshape(-1, 2).round().astype(np.int32)
        if len(pts) >= 3:
            cv2.fillPoly(m, [pts], 1)
    return m.astype(bool)


def build_occluder_bank(
    *,
    lvis_json_zip: Path,
    train_img_dir: Path,
    out: Path,
    max_items: int = 3000,
    per_category_cap: int = 400,
    min_side: int = 48,
    max_side: int = 320,
    seed: int = 0,
) -> dict:
    """학습 분할 사진에서 천 종류 물체를 오려 BGRA PNG로 저장한다 (테스트 사진은 쓰지 않음)."""
    from .lvis_prep import load_lvis

    d = load_lvis(lvis_json_zip)
    cats = {}
    for c in d["categories"]:
        names = {c["name"], *(c.get("synonyms") or [])}
        if names & CLOTH_NAMES:
            cats[c["id"]] = c["name"]
    train_ids = {int(p.stem) for p in train_img_dir.glob("*.jpg") if p.stem.isdigit()}
    anns = [
        a
        for a in d["annotations"]
        if a["category_id"] in cats
        and a["image_id"] in train_ids
        and min(a["bbox"][2], a["bbox"][3]) >= min_side
    ]
    del d
    rng = random.Random(seed)
    anns.sort(key=lambda a: a["id"])
    rng.shuffle(anns)
    out.mkdir(parents=True, exist_ok=True)
    per_cat: dict[str, int] = {}
    meta = []
    for a in anns:
        if len(meta) >= max_items:
            break
        cname = cats[a["category_id"]]
        if per_cat.get(cname, 0) >= per_category_cap:
            continue
        img = imread(train_img_dir / f"{a['image_id']:012d}.jpg")
        h, w = img.shape[:2]
        m = _poly_mask(a.get("segmentation"), h, w)
        x, y, bw, bh = (int(round(v)) for v in a["bbox"])
        x2, y2 = min(w, x + bw), min(h, y + bh)
        x, y = max(0, x), max(0, y)
        if x2 - x < min_side or y2 - y < min_side:
            continue
        crop_m = m[y:y2, x:x2]
        if crop_m.mean() < 0.25:  # 마스크가 박스의 25% 미만 = 가늘거나 대부분 가려진 물체 → 제외
            continue
        crop = img[y:y2, x:x2]
        s = min(1.0, max_side / max(crop.shape[:2]))
        if s < 1.0:
            crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            crop_m = cv2.resize(
                crop_m.astype(np.uint8),
                (crop.shape[1], crop.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)
        bgra = np.dstack([crop, (crop_m * 255).astype(np.uint8)])
        name = f"occ_{len(meta):05d}.png"
        imwrite(out / name, bgra)
        meta.append(
            {
                "file": name,
                "category": cname,
                "src_image": f"{a['image_id']:012d}.jpg",
                "ann_id": a["id"],
            }
        )
        per_cat[cname] = per_cat.get(cname, 0) + 1
    stats = {
        "source": f"{lvis_json_zip.name} 주석 + 학습 분할 사진",
        "matched_lvis_categories": sorted(set(cats.values())),
        "candidates": len(anns),
        "items": len(meta),
        "per_category": per_cat,
        "rule": "학습 분할 사진만 사용(테스트 누수 없음), 짧은 변 >= min_side, 마스크/박스 >= 0.25",
    }
    write_json(out / "bank_meta.json", meta)
    write_json(out / "bank_stats.json", stats)
    log(f"  실제 물체 가림막: {len(meta)}개 (카테고리 {len(per_cat)}종: {per_cat})")
    return stats


def load_occluder_bank(bank_dir: Path | None) -> list[dict]:
    """[{bgr, alpha(float 0~1), category}]. 폴더가 없거나 비어 있으면 빈 목록."""
    if not bank_dir or not (bank_dir / "bank_meta.json").is_file():
        return []
    out = []
    for m in json.loads((bank_dir / "bank_meta.json").read_text(encoding="utf-8")):
        data = np.frombuffer((bank_dir / m["file"]).read_bytes(), np.uint8)
        im = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
        if im is None or im.ndim != 3 or im.shape[2] != 4:
            continue
        out.append(
            {
                "bgr": im[..., :3],
                "alpha": im[..., 3].astype(np.float32) / 255.0,
                "category": m["category"],
            }
        )
    return out


def _place_real(
    h: int, w: int, obj: np.ndarray, area: int, target: float, item: dict, rng: random.Random
):
    """실제 물체 가림막을 물체 위 임의 위치에 놓는다. 반환: (전체 크기 알파, 전체 크기 BGR) 또는
    None."""
    a0 = item["alpha"]
    occ_area = float((a0 > 0.5).sum())
    if occ_area < 16:
        return None
    s = math.sqrt(target * area / occ_area) * rng.uniform(0.9, 1.4)
    nw, nh = max(4, int(a0.shape[1] * s)), max(4, int(a0.shape[0] * s))
    if nw > 2 * w or nh > 2 * h:
        return None
    bgr = cv2.resize(item["bgr"], (nw, nh), interpolation=cv2.INTER_LINEAR)
    al = cv2.resize(a0, (nw, nh), interpolation=cv2.INTER_LINEAR)
    if rng.random() < 0.5:
        bgr, al = bgr[:, ::-1], al[:, ::-1]
    ys, xs = np.nonzero(obj)
    i = rng.randrange(len(xs))
    x0, y0 = int(xs[i]) - nw // 2, int(ys[i]) - nh // 2
    X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(w, x0 + nw), min(h, y0 + nh)
    if X1 <= X0 or Y1 <= Y0:
        return None
    A = np.zeros((h, w), np.float32)
    B = np.zeros((h, w, 3), np.float32)
    A[Y0:Y1, X0:X1] = al[Y0 - y0 : Y1 - y0, X0 - x0 : X1 - x0]
    B[Y0:Y1, X0:X1] = bgr[Y0 - y0 : Y1 - y0, X0 - x0 : X1 - x0] * rng.uniform(0.8, 1.2)
    A = cv2.GaussianBlur(A, (0, 0), 1.2)
    return A, np.clip(B, 0, 255)


def _objects(label_path: Path, w: int, h: int):
    objs = []
    if not label_path.is_file():
        return objs
    lines = [ln for ln in label_path.read_text(encoding="utf-8").splitlines() if ln.split()]
    for k, line in enumerate(lines):  # k = 평가 코드(read_gt)의 정답 순번과 같다
        t = line.split()
        if len(t) < 7:
            continue
        pts = (np.array([float(x) for x in t[1:]]).reshape(-1, 2) * [w, h]).astype(np.int32)
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [pts], 1)
        objs.append((k, m.astype(bool)))
    return objs


def occlude_image(
    img: np.ndarray,
    label_path: Path,
    rng: random.Random,
    cover=(0.25, 0.6),
    max_objects=2,
    bank: list[dict] | None = None,
    real_prob: float = 0.0,
):
    """큰 물체 1~2개를 천(또는 실제 물체 가림막)으로 일부 덮는다.
    반환: (가린 이미지, [{line, covered_fraction(, occluder)}]).
    bank가 없거나 real_prob=0이면 난수 사용 순서까지 max와 같다(같은 seed → 같은 가림 테스트)."""
    h, w = img.shape[:2]
    objs = [(k, m) for k, m in _objects(label_path, w, h) if m.sum() >= 0.015 * h * w]
    if not objs:
        return None, []
    rng.shuffle(objs)
    out = img.copy()
    info = []
    for k, m in objs[: rng.randint(1, max_objects)]:
        area = int(m.sum())
        ys, xs = np.nonzero(m)
        target = rng.uniform(*cover)
        use_real = bool(bank) and real_prob > 0 and rng.random() < real_prob
        if use_real:
            placed = None
            for _ in range(8):
                item = bank[rng.randrange(len(bank))]
                p = _place_real(h, w, m, area, target, item, rng)
                if p is None:
                    continue
                frac = ((p[0] > 0.5) & m).sum() / area
                if 0.2 <= frac <= 0.7:
                    placed = (p, frac, item["category"])
                    break
            if placed is None:
                continue
            (A, B), frac, cat = placed
            out = (out.astype(np.float32) * (1 - A[..., None]) + B * A[..., None]).astype(np.uint8)
            info.append(
                {"line": k, "covered_fraction": round(float(frac), 3), "occluder": f"real:{cat}"}
            )
            continue
        best = None
        for _ in range(8):
            i = rng.randrange(len(xs))
            r = math.sqrt(target * area / math.pi) * rng.uniform(0.9, 1.4)
            b = blob(h, w, xs[i], ys[i], r, rng)
            frac = (b & m).sum() / area
            if 0.2 <= frac <= 0.7:
                best = (b, frac)
                break
        if best is None:
            continue
        b, frac = best
        tex = cloth_texture(h, w, rng)
        alpha = cv2.GaussianBlur(b.astype(np.float32), (0, 0), 1.5)[..., None]
        out = (out.astype(np.float32) * (1 - alpha) + tex.astype(np.float32) * alpha).astype(
            np.uint8
        )
        rec = {"line": k, "covered_fraction": round(float(frac), 3)}
        if bank:
            rec["occluder"] = "cloth"
        info.append(rec)
    return (out if info else None), info


def _link(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        dst.hardlink_to(src)
    except OSError:
        shutil.copy2(src, dst)


def repeat_factors(
    label_dir: Path, n_classes: int, t: float, max_repeat: float
) -> tuple[dict, dict]:
    """학습 라벨에서 사진별 반복 계수 r (LVIS Repeat Factor Sampling).
    반환: ({사진 stem: r}, {클래스 번호: 그 클래스가 있는 학습 사진 비율 f_c})."""
    per_img = {}
    cnt = [0] * n_classes
    files = sorted(label_dir.glob("*.txt"))
    for lp in files:
        cl = {
            int(ln.split()[0]) for ln in lp.read_text(encoding="utf-8").splitlines() if ln.split()
        }
        per_img[lp.stem] = cl
        for c in cl:
            if 0 <= c < n_classes:
                cnt[c] += 1
    n = max(1, len(files))
    f = {c: cnt[c] / n for c in range(n_classes)}
    rc = {c: (max(1.0, math.sqrt(t / f[c])) if f[c] > 0 else 1.0) for c in range(n_classes)}
    r = {
        stem: min(max_repeat, max([rc[c] for c in cl if c in rc] or [1.0]))
        for stem, cl in per_img.items()
    }
    return r, f


def _build_test(
    base: Path, out_test: Path, rng: random.Random, bank=None, real_prob: float = 0.0
) -> dict:
    import yaml

    meta = {}
    for ip in sorted((base / "images" / "test").glob("*")):
        lp = base / "labels" / "test" / (ip.stem + ".txt")
        img = imread(ip)
        occ, info = occlude_image(img, lp, rng, bank=bank, real_prob=real_prob)
        dst = out_test / "images" / "test" / ip.name
        if occ is not None:
            imwrite(dst, occ, [cv2.IMWRITE_JPEG_QUALITY, 95])
        else:
            _link(ip, dst)
        if lp.is_file():
            _link(lp, out_test / "labels" / "test" / lp.name)
        meta[ip.name] = info
    names = yaml.safe_load((base / "data.yaml").read_text(encoding="utf-8"))["names"]
    (out_test / "data.yaml").write_text(
        yaml.safe_dump(
            {
                "path": str(out_test.resolve()),
                "train": "images/test",
                "val": "images/test",
                "test": "images/test",
                "names": names,
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    write_json(out_test / "occlusion_meta.json", meta)
    fed = base / "test_federated_meta.json"
    if fed.is_file():
        shutil.copy2(fed, out_test / "test_federated_meta.json")
    return meta


def build_occlusion_sets(
    *,
    base: Path,
    out_train: Path,
    out_test: Path,
    train_fraction: float,
    seed: int = 0,
    bank: list[dict] | None = None,
    real_prob: float = 0.0,
    rfs: dict | None = None,
) -> dict:
    """(1) 학습용: 원본 train (+ 드문 품목 반복 사본) + 가린 사본(train_fraction 비율) / 원본
    val·test 그대로
    (2) 평가용: 테스트 사진 전체를 합성 천으로 가린 세트 + occlusion_meta.json.
        out_test에 data.yaml·occlusion_meta.json이 이미 있으면(max 가림 테스트 재사용) 다시 만들지
        않는다.
    bank·real_prob: 학습 가림에 실제 물체 가림막을 섞는 비율. rfs: {threshold, max_repeat} (없으면
    반복 없음).
    bank·rfs가 없으면 max와 같은 결과를 만든다."""
    import yaml

    names = yaml.safe_load((base / "data.yaml").read_text(encoding="utf-8"))["names"]
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names)]
    rng = random.Random(seed)
    n_occ = n_real = n_rfs = 0
    rf, freq = {}, {}
    if rfs:
        rf, freq = repeat_factors(
            base / "labels" / "train",
            len(names),
            float(rfs["threshold"]),
            float(rfs.get("max_repeat", 3.0)),
        )
    rfs_rng = random.Random(seed + 7)
    rfs_per_class: dict[str, int] = {}
    for split in ("train", "val", "test"):
        for ip in sorted((base / "images" / split).glob("*")):
            lp = base / "labels" / split / (ip.stem + ".txt")
            copies = [ip.stem]
            if split == "train" and rf.get(ip.stem, 1.0) > 1.0:
                r = rf[ip.stem]
                extra = int(math.floor(r)) - 1 + (1 if rfs_rng.random() < r - math.floor(r) else 0)
                copies += [f"{ip.stem}_rfs{j}" for j in range(1, extra + 1)]
                if extra and lp.is_file():
                    cl = {
                        int(x.split()[0])
                        for x in lp.read_text(encoding="utf-8").splitlines()
                        if x.split()
                    }
                    for c in cl:
                        rfs_per_class[names[c]] = rfs_per_class.get(names[c], 0) + extra
                n_rfs += extra
            for stem in copies:
                _link(ip, out_train / "images" / split / f"{stem}{ip.suffix}")
                if lp.is_file():
                    _link(lp, out_train / "labels" / split / f"{stem}.txt")
                if split == "train" and rng.random() < train_fraction:
                    img = imread(ip)
                    occ, info = occlude_image(img, lp, rng, bank=bank, real_prob=real_prob)
                    if occ is not None:
                        imwrite(
                            out_train / "images" / "train" / f"{stem}_occ.jpg",
                            occ,
                            [cv2.IMWRITE_JPEG_QUALITY, 92],
                        )
                        shutil.copy2(lp, out_train / "labels" / "train" / f"{stem}_occ.txt")
                        n_occ += 1
                        n_real += any(str(x.get("occluder", "")).startswith("real") for x in info)
    (out_train / "data.yaml").write_text(
        yaml.safe_dump(
            {
                "path": str(out_train.resolve()),
                "train": "images/train",
                "val": "images/val",
                "test": "images/test",
                "names": dict(enumerate(names)),
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    if (out_test / "data.yaml").is_file() and (out_test / "occlusion_meta.json").is_file():
        meta = json.loads((out_test / "occlusion_meta.json").read_text(encoding="utf-8"))
        test_note = "기존 가림 테스트 재사용"
    else:
        meta = _build_test(base, out_test, random.Random(seed + 1))
        test_note = "새로 생성(합성 천)"
    stats = {
        "train_occluded_copies": n_occ,
        "train_occluded_copies_with_real_occluder": n_real,
        "real_occluder_prob": real_prob,
        "occluder_bank_items": len(bank or []),
        "rfs": (
            {
                "threshold": rfs["threshold"],
                "max_repeat": rfs.get("max_repeat", 3.0),
                "extra_copies": n_rfs,
                "extra_copies_by_class": rfs_per_class,
                "train_image_fraction_by_class": {names[c]: round(v, 5) for c, v in freq.items()},
            }
            if rfs
            else None
        ),
        "test_images": len(meta),
        "test_images_occluded": sum(1 for v in meta.values() if v),
        "test_objects_occluded": sum(len(v) for v in meta.values()),
        "test_note": test_note,
        "label_rule": "가리기 전 전체 윤곽(amodal) 유지",
        "kind": "합성 천 가림" + (" + 실제 물체 가림막" if n_real else ""),
    }
    write_json(out_train / "occlusion_stats.json", stats)
    log(
        f"  가림 학습 세트: 가린 사본 {n_occ}장(실제 물체 {n_real}장), 드문 품목 반복 사본 "
        f"{n_rfs}장, "
        f"가림 테스트 {stats['test_images_occluded']}/{len(meta)}장 ({test_note})"
    )
    return stats


def build_real_occlusion_test(
    *, base: Path, out_test: Path, bank: list[dict], seed: int = 0
) -> dict:
    """테스트 사진의 큰 물체를 실제 물체 가림막(학습 사진에서 오린 천 종류)으로 덮은 평가 세트."""
    if not bank:
        raise RuntimeError("실제 물체 가림막이 0개라 실제 물체 가림 테스트를 만들 수 없습니다")
    meta = _build_test(base, out_test, random.Random(seed + 101), bank=bank, real_prob=1.0)
    stats = {
        "test_images": len(meta),
        "test_images_occluded": sum(1 for v in meta.values() if v),
        "test_objects_occluded": sum(len(v) for v in meta.values()),
        "occluder_bank_items": len(bank),
        "kind": "실제 물체 가림막(LVIS 학습 사진에서 오린 천 종류)",
        "label_rule": "가리기 전 전체 윤곽(amodal) 유지",
    }
    write_json(out_test / "occlusion_stats.json", stats)
    log(f"  실제 물체 가림 테스트: {stats['test_images_occluded']}/{len(meta)}장")
    return stats


def save_examples(out_test: Path, base: Path, dst: Path, n: int = 4):
    """가림 전후 예시 그림 (보고서용)."""
    meta = json.loads((out_test / "occlusion_meta.json").read_text(encoding="utf-8"))
    names = [k for k, v in meta.items() if v][:n]
    for nm in names:
        a = imread(base / "images" / "test" / nm)
        b = imread(out_test / "images" / "test" / nm)
        s = 360 / a.shape[0]
        pair = np.hstack([cv2.resize(a, None, fx=s, fy=s), cv2.resize(b, None, fx=s, fy=s)])
        imwrite(
            dst / f"occlusion_example_{Path(nm).stem}.jpg", pair, [cv2.IMWRITE_JPEG_QUALITY, 88]
        )
