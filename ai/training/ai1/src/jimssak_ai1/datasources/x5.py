"""max5 학습 세트 lvis_seg_x5 = max4 학습 세트(lvis_seg_x4) + 문(door) + 직접 라벨한 방 사진.

- 문: LVIS에 문 품목이 없다(doorknob만). HomeObjects-3K(실내 사진 약 2.7천 장)의 문 '상자'를
  네 꼭짓점 다각형으로 바꿔 윤곽 대신 쓴다. 문은 대부분 직사각형이라 근사가 크게 틀리지 않지만,
  비스듬히 찍힌 문은 사다리꼴이라 상자보다 작다 — 이 근사는 보고서에 밝힌다.
  HomeObjects 사진의 다른 물건(침대·소파 등)은 상자만 있고 윤곽이 없어 라벨을 붙이지 않는다.
  대신 라벨 누락 보정 표(fed_valid)에 '이 사진은 문만 확인됨'으로 적어, 다른 품목의 '없다' 신호를
  줄인다(max4 라벨 누락 보정과 같은 방식).
- 직접 라벨: data_tools/label_draft.py to-coco 결과(COCO 다각형). 품목 목록에 없는 이름
  (pc_tower·sink·stove 등)은 버린다 → 그 자리는 배경으로 학습된다(지금 품목 기준으로는 맞음).
  사진 수가 적어 repeat번 복제해 넣는다. 표에 없는 사진 = 모든 품목 확인됨(빠짐없이 라벨한 사진).
- 문 시험(door_test): HomeObjects val 사진, 문 상자만 정답. 다른 물건은 평가하지 않는다
  (federated 규칙: 문이 있으면 pos, 없으면 neg). 학습과 같은 출처라 점수가 실제보다 좋게 나올 수
  있다.
"""

from __future__ import annotations

import json
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

from ..common import log, write_json


def _ho_names(zf: zipfile.ZipFile) -> dict[int, str]:
    import yaml

    names = yaml.safe_load(zf.read("HomeObjects-3K.yaml"))["names"]
    return {
        int(k): str(v)
        for k, v in (names.items() if isinstance(names, dict) else enumerate(names))
    }


def _rect(cx, cy, w, h) -> list[float]:
    x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
    pts = [x1, y1, x2, y1, x2, y2, x1, y2]
    return [min(1.0, max(0.0, v)) for v in pts]


def homeobjects_door(
    zip_path: Path,
    split: str,
    out_images: Path,
    out_labels: Path,
    door_id: int,
    only_with_door: bool = True,
    prefix: str = "ho_",
) -> dict:
    """HomeObjects-3K의 split(train/val) 사진에서 문 상자만 골라 YOLO-seg 라벨(사각형)로 쓴다.
    반환: {"stems": {stem: has_door}, "stats": {...}}"""
    out_images.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)
    stems, n_box = {}, 0
    with zipfile.ZipFile(zip_path) as zf:
        names = _ho_names(zf)
        src_door = [k for k, v in names.items() if v == "door"]
        if len(src_door) != 1:
            raise RuntimeError(f"HomeObjects-3K 품목에 door가 하나가 아닙니다: {names}")
        src_door = src_door[0]
        all_names = set(zf.namelist())
        for lab in sorted(
            n
            for n in all_names
            if n.startswith(f"labels/{split}/") and n.endswith(".txt")
        ):
            stem = Path(lab).stem
            img = next(
                (
                    f"images/{split}/{stem}{e}"
                    for e in (".jpg", ".jpeg", ".png")
                    if f"images/{split}/{stem}{e}" in all_names
                ),
                None,
            )
            if img is None:
                continue
            lines = []
            for line in zf.read(lab).decode("utf-8", errors="ignore").splitlines():
                t = line.split()
                if len(t) == 5 and t[0].isdigit() and int(t[0]) == src_door:
                    cx, cy, w, h = map(float, t[1:])
                    if w > 0 and h > 0:
                        lines.append(
                            f"{door_id} "
                            + " ".join(f"{v:.6f}" for v in _rect(cx, cy, w, h))
                        )
            if only_with_door and not lines:
                continue
            new = f"{prefix}{stem}"
            (out_images / f"{new}{Path(img).suffix}").write_bytes(zf.read(img))
            (out_labels / f"{new}.txt").write_text(
                "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
            )
            stems[new] = bool(lines)
            n_box += len(lines)
    stats = {
        "split": split,
        "images": len(stems),
        "images_with_door": sum(stems.values()),
        "door_boxes": n_box,
        "mask_note": "문 상자를 사각형 다각형으로 바꾼 근사 윤곽(실제 윤곽 아님)",
    }
    return {"stems": stems, "stats": stats}


def own_coco_to_yolo(
    coco_json: Path,
    image_dir: Path,
    names: list[str],
    out_images: Path,
    out_labels: Path,
    repeat: int = 1,
    prefix: str = "own_",
) -> dict:
    """직접 라벨(COCO 다각형)을 YOLO-seg로. names에 없는 이름은 버린다. repeat번 복제."""
    import os
    import shutil

    from ultralytics.data.converter import merge_multi_segment

    coco = json.loads(Path(coco_json).read_text(encoding="utf-8"))
    cats = {c["id"]: c["name"] for c in coco["categories"]}
    cid = {n: i for i, n in enumerate(names)}
    by_img: dict[int, list] = {}
    for a in coco["annotations"]:
        by_img.setdefault(a["image_id"], []).append(a)
    out_images.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)
    kept, dropped, n_img = Counter(), Counter(), 0
    for im in coco["images"]:
        src = Path(image_dir) / im["file_name"]
        if not src.is_file():
            raise FileNotFoundError(f"직접 라벨 사진이 없습니다: {src}")
        w, h = int(im["width"]), int(im["height"])
        lines = []
        for a in by_img.get(im["id"], []):
            name = cats[a["category_id"]]
            if name not in cid:
                dropped[name] += 1
                continue
            parts = [p for p in a["segmentation"] if len(p) >= 6]
            if not parts:
                continue
            if len(parts) > 1:
                poly = np.concatenate(merge_multi_segment(parts), axis=0)
            else:
                poly = np.array(parts[0], dtype=float).reshape(-1, 2)
            poly = np.clip(poly / [w, h], 0, 1)
            lines.append(
                f"{cid[name]} " + " ".join(f"{v:.6f}" for v in poly.reshape(-1))
            )
            kept[name] += 1
        txt = "\n".join(lines) + ("\n" if lines else "")
        for r in range(max(1, repeat)):
            new = f"{prefix}{Path(im['file_name']).stem}__r{r}"
            dst = out_images / f"{new}{src.suffix}"
            if not dst.exists():
                try:
                    os.link(src.resolve(), dst)
                except OSError:
                    shutil.copy2(src, dst)
            (out_labels / f"{new}.txt").write_text(txt, encoding="utf-8")
        n_img += 1
    return {
        "images": n_img,
        "repeat": max(1, repeat),
        "instances_kept": dict(kept),
        "instances_dropped_not_in_names": dict(dropped),
    }


def build_x5(
    *,
    x4: Path,
    out: Path,
    homeobjects_zip: Path | None,
    own: list[dict],
    add_names: list[str],
    link_tree,
) -> dict:
    """x4 학습 사진·라벨을 링크하고 문·직접 라벨을 더한다. own: [{coco, images, repeat}]"""
    import yaml

    from ..common import load_yaml

    d4 = load_yaml(x4 / "data.yaml")
    names = d4["names"]
    names = (
        [names[k] for k in sorted(names)] if isinstance(names, dict) else list(names)
    )
    new_names = names + [n for n in add_names if n not in names]
    st = {
        "base_x4": str(Path(x4).resolve()),
        "names_added": [n for n in add_names if n not in names],
        "linked_from_x4": {
            "images": link_tree(x4 / "images" / "train", out / "images" / "train"),
            "labels": link_tree(x4 / "labels" / "train", out / "labels" / "train"),
        },
    }
    fed = None
    if d4.get("fed_valid"):
        fed = json.loads((x4 / d4["fed_valid"]).read_text(encoding="utf-8"))
        if fed["names"] != names:
            raise RuntimeError("max4 fed_valid.json 품목 목록이 data.yaml과 다릅니다")
        fed["names"] = new_names
    if "door" in new_names and homeobjects_zip is not None:
        r = homeobjects_door(
            homeobjects_zip,
            "train",
            out / "images" / "train",
            out / "labels" / "train",
            new_names.index("door"),
        )
        st["homeobjects_door_train"] = r["stats"]
        if fed is not None:
            for s in r["stems"]:
                fed["valid"][s] = [
                    new_names.index("door")
                ]  # 문만 확인됨(다른 물건은 라벨 없음)
    st["own_labels"] = []
    for o in own:
        st["own_labels"].append(
            {
                "coco": str(o["coco"]),
                **own_coco_to_yolo(
                    Path(o["coco"]),
                    Path(o["images"]),
                    new_names,
                    out / "images" / "train",
                    out / "labels" / "train",
                    repeat=int(o.get("repeat", 1)),
                    prefix=o.get("prefix", "own_"),
                ),
            }
        )
    d = {k: v for k, v in d4.items() if k not in ("names", "path")}
    d["path"] = str(Path(out).resolve())
    d["train"] = "images/train"
    d["names"] = dict(enumerate(new_names))
    if fed is not None:
        write_json(out / "fed_valid.json", fed)
        d["fed_valid"] = "fed_valid.json"
    st["train_images_total"] = sum(1 for _ in (out / "images" / "train").iterdir())
    st["names"] = new_names
    write_json(out / "x5_stats.json", st)
    (out / "data.yaml").write_text(
        yaml.safe_dump(d, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    log(
        f"  max5 학습 세트: 사진 {st['train_images_total']}장, "
        f"품목 {len(new_names)}개(추가 {st['names_added']})"
    )
    return st


def build_door_test(*, homeobjects_zip: Path, out: Path) -> dict:
    """HomeObjects val 사진으로 문 시험 세트. names=['door'], federated meta로 문만 평가."""
    import yaml

    r = homeobjects_door(
        homeobjects_zip,
        "val",
        out / "images" / "test",
        out / "labels" / "test",
        0,
        only_with_door=False,
    )
    meta = {}
    for p in (out / "images" / "test").iterdir():
        has = r["stems"].get(p.stem, False)
        meta[p.name] = {
            "pos": ["door"] if has else [],
            "neg": [] if has else ["door"],
            "not_exhaustive": [],
        }
    write_json(out / "door_test_meta.json", meta)
    (out / "data.yaml").write_text(
        yaml.safe_dump(
            {
                "path": str(Path(out).resolve()),
                "train": "images/test",
                "val": "images/test",
                "test": "images/test",
                "names": {0: "door"},
            },
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    st = {
        **r["stats"],
        "note": "HomeObjects val(학습과 같은 출처) — 문 상자만 정답, 상자 평가만 의미 있음",
    }
    write_json(out / "door_test_stats.json", st)
    return st


CONFUSABLE = (
    "refrigerator",
    "wardrobe",
    "cabinet",
    "mirror",
    "bookshelf",
    "television",
)


def door_confusion(
    *,
    model_path: str,
    test_dir: Path,
    device: str,
    conf: float = 0.25,
    iou_thr: float = 0.5,
    imgsz: int = 640,
) -> dict:
    """정답 문마다 모델이 무엇이라고 답했는지 센다: door / 냉장고·옷장 등 다른 품목 / 못 찾음.
    (같은 자리 = 상자 IoU ≥ iou_thr, 확신도 ≥ conf. 문과 다른 품목이 모두 겹치면 문으로 센다)"""
    from ultralytics import YOLO

    from ..common import imread

    model = YOLO(model_path)
    names = {int(k): v for k, v in model.names.items()}
    cnt, n_gt = Counter(), 0
    for ip in sorted((test_dir / "images" / "test").iterdir()):
        lp = test_dir / "labels" / "test" / f"{ip.stem}.txt"
        gts = []
        im = imread(ip)
        h, w = im.shape[:2]
        for line in lp.read_text(encoding="utf-8").splitlines() if lp.is_file() else []:
            v = list(map(float, line.split()[1:]))
            xs, ys = v[0::2], v[1::2]
            gts.append([min(xs) * w, min(ys) * h, max(xs) * w, max(ys) * h])
        if not gts:
            continue
        r = model.predict(im, conf=conf, imgsz=imgsz, device=device, verbose=False)[0]
        preds = [
            (names[int(k)], b)
            for b, k in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist())
        ]
        for g in gts:
            n_gt += 1
            hit = [n for n, b in preds if _iou(g, b) >= iou_thr]
            if "door" in hit:
                cnt["door"] += 1
            elif hit:
                best = max(
                    ((n, _iou(g, b)) for n, b in preds if n in hit), key=lambda t: t[1]
                )[0]
                cnt[best if best in CONFUSABLE else "other_class"] += 1
            else:
                cnt["missed"] += 1
    out = {"n_gt_doors": n_gt, "counts": dict(cnt)}
    if n_gt:
        out["door_rate"] = round(cnt["door"] / n_gt, 4)
        out["confused_rate"] = round(
            sum(v for k, v in cnt.items() if k not in ("door", "missed")) / n_gt, 4
        )
        out["refrigerator_rate"] = round(cnt["refrigerator"] / n_gt, 4)
    out["rule"] = (
        f"정답 문 상자와 IoU≥{iou_thr}, 확신도≥{conf}인 예측의 품목 (문 예측이 있으면 문)"
    )
    return out


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0
