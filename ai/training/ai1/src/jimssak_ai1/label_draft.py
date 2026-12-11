"""라벨 초안 만들기: 영상 프레임 → (우리 모델 + YOLOE 상자) → SAM 윤곽 → labelme JSON.

초안은 정답이 아니다(모델 출력). 흐름:
  1) make_drafts  : 프레임을 뽑고 초안 윤곽을 labelme JSON으로 저장한다. 번호를 붙인 확인용 그림도
  만든다.
  2) apply_review : 초안을 본 검토 의견(이름 바꾸기·지우기·상자로 추가)을 반영한다.
                    추가할 물건은 대략적인 상자만 주면 SAM이 윤곽을 딴다.
  3) 사람 검수    : labelme에서 사진을 모두 보고 고친 뒤, 사진 표시 'reviewed'를 켜고 저장한다.
  4) labelme_to_coco : reviewed가 켜진 사진만 COCO로 바꾼다. 그 뒤 data_tools/cvat_coco_to_yolo.py를
  쓴다.

출력 폴더 구조는 data_tools/extract_frames.py와 같다(<root>/<split>/<session>_f000123.jpg,
<root>/frames_manifest.csv). 그래서 기존 변환기를 그대로 쓸 수 있다.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .common import fail, imwrite, log, read_csv, sha256_file, write_csv, write_json

# taxonomy.yaml에 아직 없는 새 품목(문은 max5에서 taxonomy에 들어감).
# 품목에 넣을지 정하기 전까지는 이름만 따로 모은다.
EXTRA = {
    "pc_tower": "컴퓨터 본체",
    "sink": "싱크대",
    "stove": "가스레인지·인덕션",
}
# 초안 전용 YOLOE 단어 → 라벨 이름. 보충 탐지(supplement.VOCAB)와 따로 둔다.
# 2026-11-30 첫 초안에서 소파 앞 낮은 테이블과 붙박이 옷장을 못 잡아 단어를 넓혔다.
YOLOE_TO_CODE = {
    "desk": "desk",
    "table": "table",
    "coffee table": "table",
    "chair": "chair",
    "stool": "stool",
    "sofa": "sofa",
    "bed": "bed",
    "mattress": "mattress",
    "bookshelf": "bookshelf",
    "wardrobe": "wardrobe",
    "closet": "wardrobe",
    "kitchen cabinet": "cabinet",
    "cabinet": "cabinet",
    "chest of drawers": "drawer_chest",
    "computer monitor": "monitor",
    "television": "television",
    "computer tower": "pc_tower",
    "floor lamp": "lamp",
    "cardboard box": "box",
    "refrigerator": "refrigerator",
    "microwave": "microwave",
    "washing machine": "washing_machine",
    "air conditioner": "air_conditioner",
    "mirror": "mirror",
    "suitcase": "suitcase",
    "electric fan": "fan",
    "door": "door",
    "sink": "sink",
    "stove": "stove",
    # 2026-12-02 실제 방 영상: 부엌 선반은 shelving unit으로 잘 잡힘.
    # 행거는 일부만, 제습기는 못 잡아
    # 검토 단계에서 상자로 더한다(dehumidifier 단어는 초안용으로만 둔다).
    "shelving unit": "shelf",
    "clothes rack": "clothes_rack",
    "dehumidifier": "dehumidifier",
}
DRAFT_VOCAB = list(YOLOE_TO_CODE)
# 상자만 주면 SAM이 침대 프레임만, 소파 일부만 따는 일이 잦아서, 상자 안 점 두 개를 더 준다.
POINT_CLASSES = {"bed", "sofa", "mattress"}
DEFAULTS = {
    "every_sec": 1.0,
    "ours_conf": 0.3,
    "ours_imgsz": 640,
    "yoloe_conf": 0.25,
    "yoloe_imgsz": 640,
    "merge_iou": 0.7,  # 이만큼 겹치면 같은 물건으로 보고 하나만 남긴다(이름이 달라도)
    "min_part_ratio": 0.05,  # 가림으로 조각난 윤곽 중 가장 큰 조각 대비 이 비율 미만은 버린다
    "min_part_px": 200,
    "eps_ratio": 0.002,  # 윤곽 단순화 정도(둘레 대비)
    "mattress_in_bed": 0.5,  # 매트리스 상자가 침대 상자 안에 이만큼 들어가면 침대 하나로 본다
}
LABELME_VERSION = "5.5.0"


def known_codes(taxonomy_codes) -> set[str]:
    return set(taxonomy_codes) | set(EXTRA)


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def merge_candidates(cands: list[dict], merge_iou: float) -> list[dict]:
    """많이 겹치는 상자는 확신도가 가장 높은 것 하나만 남기고, 나머지는 alts에 적는다."""
    out: list[dict] = []
    for c in sorted(cands, key=lambda d: -d["conf"]):
        for o in out:
            if iou(c["box"], o["box"]) >= merge_iou:
                o["alts"].append(f"{c['src']}:{c['code']} {c['conf']:.2f}")
                break
        else:
            out.append({**c, "alts": []})
    return out


def containment(inner, outer) -> float:
    ix = max(0.0, min(inner[2], outer[2]) - max(inner[0], outer[0]))
    iy = max(0.0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
    a = (inner[2] - inner[0]) * (inner[3] - inner[1])
    return ix * iy / a if a > 0 else 0.0


def fold_mattress(objs: list[dict], thr: float) -> list[dict]:
    """침대 위 매트리스는 따로 세지 않는다(정답 규칙: 프레임+매트리스 = 침대 1개)."""
    beds = [o for o in objs if o["code"] == "bed"]
    out = []
    for o in objs:
        if o["code"] == "mattress":
            host = next(
                (b for b in beds if containment(o["box"], b["box"]) >= thr), None
            )
            if host is not None:
                host["alts"].append(f"{o['src']}:mattress {o['conf']:.2f}")
                continue
        out.append(o)
    return out


def inner_points(box) -> list[list[float]]:
    x1, y1, x2, y2 = box
    cx = (x1 + x2) / 2
    return [[cx, y1 + 0.55 * (y2 - y1)], [cx, y1 + 0.3 * (y2 - y1)]]


def mask_to_polygons(mask: np.ndarray, cfg: dict) -> list[list[list[float]]]:
    m = (mask > 0).astype(np.uint8)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    areas = [cv2.contourArea(c) for c in contours]
    big = max(areas)
    polys = []
    for c, a in sorted(zip(contours, areas), key=lambda t: -t[1]):
        if a < max(cfg["min_part_px"], cfg["min_part_ratio"] * big):
            continue
        eps = max(1.0, cfg["eps_ratio"] * cv2.arcLength(c, True))
        ap = cv2.approxPolyDP(c, eps, True).reshape(-1, 2)
        if len(ap) >= 3:
            polys.append(ap.astype(float).tolist())
    return polys


def sam_shapes(
    sam, frame, boxes: list[list[float]], device: str, cfg: dict, points=None
):
    """상자마다 SAM 윤곽(여러 조각 가능)을 돌려준다.
    points[i]가 있으면 '상자만' 결과와 '상자+그 점들' 결과를 합친다(물건 일부만 따는 경우 보완)."""
    if not boxes:
        return []
    r = sam(frame, bboxes=boxes, device=device, verbose=False)[0]
    if r.masks is None:
        masks = [np.zeros(frame.shape[:2], bool) for _ in boxes]
    else:
        masks = list(r.masks.data.cpu().numpy() > 0)
    for i, pts in enumerate(points or []):
        if not pts:
            continue
        r2 = sam(
            frame,
            bboxes=[boxes[i]],
            points=[pts],
            labels=[[1] * len(pts)],
            device=device,
            verbose=False,
        )[0]
        if r2.masks is not None:
            masks[i] = masks[i] | (r2.masks.data.cpu().numpy()[0] > 0)
    return [mask_to_polygons(m, cfg) for m in masks]


def labelme_doc(
    image_name: str, h: int, w: int, shapes: list[dict], flags: dict
) -> dict:
    return {
        "version": LABELME_VERSION,
        "flags": flags,
        "shapes": shapes,
        "imagePath": image_name,
        "imageData": None,
        "imageHeight": h,
        "imageWidth": w,
    }


def shapes_from(objs: list[dict], polys: list) -> list[dict]:
    """한 물건의 조각들은 같은 group_id로 묶는다(변환 때 한 물건으로 합친다)."""
    shapes = []
    for k, (o, parts) in enumerate(zip(objs, polys)):
        for p in parts:
            shapes.append(
                {
                    "label": o["code"],
                    "points": p,
                    "group_id": k,
                    "description": o["note"],
                    "shape_type": "polygon",
                    "flags": {},
                }
            )
    return shapes


_COLORS = [
    (66, 135, 245),
    (245, 66, 66),
    (66, 245, 120),
    (245, 200, 66),
    (200, 66, 245),
    (66, 230, 245),
    (245, 66, 190),
    (140, 245, 66),
]


def draw_review(frame, shapes: list[dict]):
    """group_id 번호와 이름을 그린 확인용 그림."""
    img = frame.copy()
    over = img.copy()
    groups: dict[int, list] = {}
    for s in shapes:
        groups.setdefault(s["group_id"], []).append(s)
    for g, ss in groups.items():
        col = _COLORS[g % len(_COLORS)]
        for s in ss:
            pts = np.asarray(s["points"], np.int32)
            cv2.fillPoly(over, [pts], col)
            cv2.polylines(img, [pts], True, col, 2)
    img = cv2.addWeighted(over, 0.25, img, 0.75, 0)
    for g, ss in groups.items():
        col = _COLORS[g % len(_COLORS)]
        pts = np.concatenate([np.asarray(s["points"]) for s in ss])
        x, y = int(pts[:, 0].min()), int(pts[:, 1].min())
        text = f"#{g} {ss[0]['label']}"
        y = max(y, 22)
        cv2.putText(img, text, (x + 3, y + 18), 0, 0.7, (0, 0, 0), 4)
        cv2.putText(img, text, (x + 3, y + 18), 0, 0.7, col, 2)
    return img


def _sample(video: Path, every_sec: float, max_frames: int | None):
    from .video_io import cleanup_temp, open_video

    cap, info, tmp = open_video(video)
    fps = info.fps or 30
    next_t, idx, kept = 0.0, 0, 0
    try:
        while max_frames is None or kept < max_frames:
            ok, fr = cap.read()
            if not ok:
                break
            t = idx / fps
            if t + 1e-6 >= next_t:
                yield idx, t, fr
                kept += 1
                next_t += every_sec
            idx += 1
    finally:
        cap.release()
        cleanup_temp(tmp)


def make_drafts(
    video: Path,
    out_root: Path,
    session_id: str,
    split: str,
    room_id: str,
    our_weights: Path,
    yoloe_weights: Path,
    text_pe: Path,
    sam_weights: Path,
    taxonomy_codes,
    device: str = "cpu",
    cfg: dict | None = None,
    max_frames: int | None = None,
) -> dict:
    import time

    from ultralytics import SAM, YOLO

    from .supplement import load_model

    cfg = {**DEFAULTS, **(cfg or {})}
    codes = known_codes(taxonomy_codes)
    bad = sorted({c for c in YOLOE_TO_CODE.values() if c} - codes)
    if bad:
        fail(f"YOLOE 대응 이름이 품목 목록에 없습니다: {bad}")
    ours = YOLO(str(our_weights))
    ours_names = ours.names
    yoloe = load_model(yoloe_weights, text_pe, vocab=DRAFT_VOCAB)
    sam = SAM(str(sam_weights))
    (out_root / split).mkdir(parents=True, exist_ok=True)
    (out_root / "_review").mkdir(exist_ok=True)
    manifest, t0, n_obj = [], time.perf_counter(), 0
    for idx, t, fr in _sample(video, cfg["every_sec"], max_frames):
        h, w = fr.shape[:2]
        cands = []
        r = ours.predict(
            fr,
            conf=cfg["ours_conf"],
            imgsz=cfg["ours_imgsz"],
            device=device,
            verbose=False,
        )[0]
        for b, c, k in zip(
            r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist()
        ):
            code = ours_names[int(k)]
            if code in codes:
                cands.append({"code": code, "conf": float(c), "box": b, "src": "ours"})
        r = yoloe.predict(
            fr,
            conf=cfg["yoloe_conf"],
            imgsz=cfg["yoloe_imgsz"],
            device=device,
            verbose=False,
        )[0]
        for b, c, k in zip(
            r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist()
        ):
            code = YOLOE_TO_CODE.get(DRAFT_VOCAB[int(k)])
            if code:
                cands.append({"code": code, "conf": float(c), "box": b, "src": "yoloe"})
        objs = fold_mattress(
            merge_candidates(cands, cfg["merge_iou"]), cfg["mattress_in_bed"]
        )
        for o in objs:
            o["note"] = f"draft {o['src']} {o['conf']:.2f}" + (
                f" | also: {', '.join(o['alts'])}" if o["alts"] else ""
            )
        polys = sam_shapes(
            sam,
            fr,
            [o["box"] for o in objs],
            device,
            cfg,
            points=[
                inner_points(o["box"]) if o["code"] in POINT_CLASSES else None
                for o in objs
            ],
        )
        shapes = shapes_from(objs, polys)
        n_obj += len({s["group_id"] for s in shapes})
        name = f"{session_id}_f{idx:06d}.jpg"
        imwrite(out_root / split / name, fr, [cv2.IMWRITE_JPEG_QUALITY, 95])
        doc = labelme_doc(name, h, w, shapes, {"reviewed": False})
        (out_root / split / (Path(name).stem + ".json")).write_text(
            json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        imwrite(
            out_root / "_review" / name,
            draw_review(fr, shapes),
            [cv2.IMWRITE_JPEG_QUALITY, 85],
        )
        manifest.append(
            {
                "file": f"{split}/{name}",
                "split": split,
                "session_id": session_id,
                "room_id": room_id,
                "group_id": "",
                "frame_idx": idx,
                "time_sec": round(t, 3),
                "width": w,
                "height": h,
                "sharpness": round(
                    float(
                        cv2.Laplacian(
                            cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), cv2.CV_64F
                        ).var()
                    ),
                    1,
                ),
            }
        )
    write_csv(
        out_root / "frames_manifest.csv",
        manifest,
        list(manifest[0]) if manifest else ["file"],
    )
    meta = {
        "video": str(video),
        "video_sha256": sha256_file(video),
        "session_id": session_id,
        "split": split,
        "frames": len(manifest),
        "draft_objects": n_obj,
        "seconds": round(time.perf_counter() - t0, 1),
        "weights": {
            "ours": {"path": str(our_weights), "sha256": sha256_file(our_weights)},
            "yoloe": {"path": str(yoloe_weights), "sha256": sha256_file(yoloe_weights)},
            "sam": {"path": str(sam_weights), "sha256": sha256_file(sam_weights)},
        },
        "cfg": cfg,
        "note": "초안은 모델 출력이다. 사람이 검수해 reviewed를 켠 사진만 학습에 쓴다.",
    }
    write_json(out_root / "draft_meta.json", meta)
    return meta


def apply_review(
    frames_root: Path,
    review: dict,
    sam_weights: Path,
    taxonomy_codes,
    reviewer: str,
    device: str = "cpu",
    cfg: dict | None = None,
    force: bool = False,
) -> dict:
    """review = {"<이미지 파일명>": {"relabel": {"3": "door"}, "delete": [5],
    "merge": [[2, 3, 4]], "add": [{"label": "pc_tower", "box": [x1, y1, x2, y2],
    "points": [[x, y]]}], "note": "..."}}.
    merge: 한 물건이 여러 번호로 쪼개진 경우 첫 번호로 묶는다(이름은 첫 번호 것, relabel 뒤 기준).
    add의 points(선택): 물건 위의 점. 상자만으로 일부만 잡히는 경우 함께 준다.
    번호는 확인용 그림의 #번호(group_id)다. 처리한 사진은 jimssak.checked_by에 검토자를 적는다.
    reviewed는 켜지 않는다(사람 검수 표시)."""
    from ultralytics import SAM

    cfg = {**DEFAULTS, **(cfg or {})}
    codes = known_codes(taxonomy_codes)
    man = {
        Path(r["file"]).name: r for r in read_csv(frames_root / "frames_manifest.csv")
    }
    sam = None
    stats = {
        "images": 0,
        "relabel": 0,
        "delete": 0,
        "merge": 0,
        "add": 0,
        "add_failed": [],
    }
    for name, rv in review.items():
        if name not in man:
            fail(f"목록에 없는 사진: {name}")
        jp = frames_root / man[name]["file"]
        jp = jp.with_suffix(".json")
        doc = json.loads(jp.read_text(encoding="utf-8"))
        info = doc.setdefault("jimssak", {})
        if info.get("checked_by") and not force:
            fail(f"이미 검토를 반영한 사진입니다(다시 하려면 force): {name}")
        relabel = {int(k): v for k, v in rv.get("relabel", {}).items()}
        delete = {int(k) for k in rv.get("delete", [])}
        for v in list(relabel.values()) + [a["label"] for a in rv.get("add", [])]:
            if v not in codes:
                fail(f"{name}: 품목 목록에 없는 이름 {v}")
        groups = {s["group_id"] for s in doc["shapes"]}
        merges = [[int(g) for g in m] for m in rv.get("merge", [])]
        unknown = (set(relabel) | delete | {g for m in merges for g in m}) - groups
        if unknown:
            fail(f"{name}: 없는 번호 {sorted(unknown)}")
        kept = []
        for s in doc["shapes"]:
            g = s["group_id"]
            if g in delete:
                continue
            if g in relabel and relabel[g] != s["label"]:
                s["description"] += f" | {reviewer}: {s['label']}→{relabel[g]}"
                s["label"] = relabel[g]
            kept.append(s)
        for m in merges:
            if len(m) < 2 or set(m) & delete:
                fail(f"{name}: 묶기는 지우지 않는 번호 2개 이상이어야 합니다 {m}")
            head = next(s for s in kept if s["group_id"] == m[0])
            for s in kept:
                if s["group_id"] in m[1:]:
                    if s["label"] != head["label"]:
                        s["description"] += (
                            f" | {reviewer}: {s['label']}→{head['label']}"
                        )
                    s["label"], s["group_id"] = head["label"], m[0]
                    s["description"] += f" | {reviewer}: merged into #{m[0]}"
            stats["merge"] += len(m) - 1
        stats["relabel"] += sum(1 for g in relabel if g not in delete)
        stats["delete"] += len(delete)
        adds = rv.get("add", [])
        if adds:
            if sam is None:
                sam = SAM(str(sam_weights))
            fr = cv2.imread(str(jp.with_suffix(".jpg")))
            polys = sam_shapes(
                sam,
                fr,
                [a["box"] for a in adds],
                device,
                cfg,
                points=[a.get("points") for a in adds],
            )
            nxt = max(groups, default=-1) + 1
            for a, parts in zip(adds, polys):
                if not parts:
                    stats["add_failed"].append({"image": name, **a})
                    continue
                for p in parts:
                    kept.append(
                        {
                            "label": a["label"],
                            "points": p,
                            "group_id": nxt,
                            "description": f"{reviewer}: added from box {a['box']}",
                            "shape_type": "polygon",
                            "flags": {},
                        }
                    )
                nxt += 1
                stats["add"] += 1
        doc["shapes"] = kept
        # labelme의 flags는 체크박스(참/거짓)만 담으므로, 검토 기록은 별도 키에 둔다
        # (labelme는 모르는 최상위 키를 그대로 보존해 저장한다).
        info["checked_by"] = reviewer
        if rv.get("note"):
            info["check_note"] = rv["note"]
        jp.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
        fr = cv2.imread(str(jp.with_suffix(".jpg")))
        imwrite(
            frames_root / "_review" / name,
            draw_review(fr, kept),
            [cv2.IMWRITE_JPEG_QUALITY, 85],
        )
        stats["images"] += 1
    return stats


def labelme_to_coco(
    frames_root: Path, taxonomy_codes, extra_as_other: bool = False
) -> tuple[dict, dict]:
    """flags.reviewed가 켜진 labelme JSON만 COCO(다각형)로 바꾼다.
    extra_as_other: 아직 품목 목록에 없는 새 이름(pc_tower 등)을 'other'로 바꿔, 지금 품목으로
    학습할 때 변환기가 받아들이게 한다('other'는 변환기에서 학습 제외)."""
    codes = known_codes(taxonomy_codes)
    rows = read_csv(frames_root / "frames_manifest.csv")
    images, anns, used = [], [], {}
    report = {"reviewed": 0, "not_reviewed": [], "extra_to_other": 0}
    for r in rows:
        jp = (frames_root / r["file"]).with_suffix(".json")
        if not jp.is_file():
            report["not_reviewed"].append(r["file"])
            continue
        doc = json.loads(jp.read_text(encoding="utf-8"))
        if doc.get("flags", {}).get("reviewed") is not True:
            report["not_reviewed"].append(r["file"])
            continue
        report["reviewed"] += 1
        iid = len(images) + 1
        images.append(
            {
                "id": iid,
                "file_name": Path(r["file"]).name,
                "width": int(doc["imageWidth"]),
                "height": int(doc["imageHeight"]),
            }
        )
        groups: dict = {}
        for k, s in enumerate(doc["shapes"]):
            if s.get("shape_type", "polygon") != "polygon" or len(s["points"]) < 3:
                fail(
                    f"{jp.name}: 다각형이 아닌 도형/점 3개 미만 (#{s.get('group_id')})"
                )
            lab = s["label"]
            if lab not in codes:
                fail(f"{jp.name}: 품목 목록에 없는 이름 {lab}")
            if extra_as_other and lab in EXTRA:
                lab = "other"
                report["extra_to_other"] += 1
            gid = s.get("group_id")
            key = (lab, gid) if gid is not None else (lab, f"_solo{k}")
            groups.setdefault(key, []).append(s["points"])
        for (lab, _), parts in groups.items():
            cid = used.setdefault(lab, len(used) + 1)
            seg = [list(np.asarray(p, float).reshape(-1)) for p in parts]
            allp = np.concatenate([np.asarray(p, float) for p in parts])
            x1, y1 = allp.min(0)
            x2, y2 = allp.max(0)
            area = float(sum(cv2.contourArea(np.asarray(p, np.float32)) for p in parts))
            anns.append(
                {
                    "id": len(anns) + 1,
                    "image_id": iid,
                    "category_id": cid,
                    "segmentation": seg,
                    "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                    "area": area,
                    "iscrowd": 0,
                }
            )
    coco = {
        "images": images,
        "annotations": anns,
        "categories": [{"id": i, "name": n} for n, i in used.items()],
    }
    if not report["reviewed"]:
        log("검수 완료(reviewed) 사진이 없습니다")
    return coco, report
