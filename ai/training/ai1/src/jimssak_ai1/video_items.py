"""입력 영상 결과 → 임베딩 기반 재등장 연결 + 백엔드/Depth 연동용 물품 JSON.

실제 치수·부피 측정 기능은 없으므로 dimensions_cm=null, box_fit='unknown'(판단 보류).
이사 후 영상이 없으면 missing_status='not_evaluated', 전후 비교가 없으면
damage_status='not_comparable'.

규칙 (실제 영상 비교 후 추가)
- 재등장 연결 임계값 하한 RELINK_MIN_THRESHOLD=0.85. 학습 단계가 고른 0.30은 합성 영상에서
  0.30~0.75가 모두 같은 점수라 동률 중 가장 낮은 값이 뽑힌 것이고, 실제 영상에서는 다른 물건
  (책상 의자↔바 의자 0.84, 스탠드↔인터폰 0.80)까지 합쳤다. 맞게 합친 쌍은 0.89 이상이었다.
  0.85는 실제 영상 1개로 정한 임시값이다 — 다른 영상으로 다시 확인해야 한다.
- TV와 모니터는 이사에서 같은 물건(화면)으로 다룬다: 재등장 연결 때 같은 품목으로 비교하고,
  목록 한국어 이름을 'TV·모니터'로 통일한다(class_name은 모델 품목 그대로 둔다).
- 붙박이 묶음(builtin.py)에 든 물품은 이사 목록(items)에서 빼서 excluded_builtin으로 옮긴다.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .common import imread, read_csv, write_csv, write_json
from .pipeline import ITEM_FIELDS
from .tracking.bench import group_tracks

SCHEMA_VERSION = "jimssak.item.v1"
RELINK_MIN_THRESHOLD = 0.85
# 같은 물건의 다른 이름(재등장 연결·같은 순간 합치기에서 한 묶음으로 본다).
# 2026-12-02: 침대·매트리스 추가
RELINK_CLASS = {"television": "screen", "monitor": "screen", "mattress": "bed"}
DISPLAY_KO = {"television": "TV·모니터", "monitor": "TV·모니터"}
# 같은 순간 같은 자리 중복 이름표 묶기(same_object_groups). 영상 3개(방 2·책상 1)에서 한 모니터에
# monitor·television이 동시에 붙거나, 잘린 모습이 따로 잡혀 화면이 2~3번 세어진 것을 보고 넣음.
# 2026-12-02 시연 영상: 침대·매트리스 4개, 등받이 두 개짜리 의자 2개,
#   선반 윗칸까지 잡은 전자레인지 3개.
# 수납장·상자는 넣지 않는다(문짝이 나란히 붙거나 상자를 쌓은 경우 실제로 여러 개).
# 2026-12-03 시연 영상(max6): 행거 한 대가 3번(상자가 서로 97~99% 안에 듦)
#   → 행거·선반·책장·제습기 추가.
# cross_*: 이름이 다른 두 트랙도 같은 순간 상자가 거의 같으면(IoU ≥ cross_iou) 한 물건으로 본다.
#   시연 영상에서 제습기 하나에 dehumidifier·lamp가 IoU 0.99로 함께 붙음. 수납장·상자는 제외
#   (붙박이 줄 판정이 품목 이름을 쓰므로 섞지 않는다).
SAME_OBJECT = {
    "families": {"screen", "bed", "chair", "sofa", "microwave", "refrigerator", "desk", "table",
                 "clothes_rack", "shelf", "bookshelf", "dehumidifier"},
    "iou": 0.5,
    "contain": 0.85,
    "min_frames": 2,
    "min_ratio": 0.5,
    "cross_iou": 0.9,
    "cross_skip": {"cabinet", "box"},
}
# 묶인 그룹의 이름: 이 이름이 묶음 안에 있으면 그것을 쓴다(매트리스 조각보다 침대 전체)
FAMILY_NAME = {"bed": "bed"}


def effective_relink_threshold(
    selected: float | None, floor: float | None = None
) -> float:
    """학습 단계가 고른 값과 하한 중 큰 값. selected가 없으면 하한."""
    floor = RELINK_MIN_THRESHOLD if floor is None else float(floor)
    return max(float(selected), floor) if selected is not None else floor


def track_crops_from_run(run_dir: Path, pid: str) -> list[np.ndarray]:
    paths = sorted((run_dir / "items" / pid).glob("rep*_crop.jpg")) + [
        run_dir / "tracks" / f"{pid}_first.jpg",
        run_dir / "tracks" / f"{pid}_last.jpg",
    ]
    return [imread(p) for p in paths if p.is_file()]


def embed_tracks(run_dir: Path, embedder) -> dict[str, np.ndarray]:
    items = read_csv(run_dir / "items.csv")
    E = {}
    for r in items:
        cs = track_crops_from_run(run_dir, r["pred_item_id"])
        if cs:
            z = embedder.embed(cs).mean(0)
            E[r["pred_item_id"]] = z / max(np.linalg.norm(z), 1e-12)
    return E


def _box_overlap(a, b) -> tuple[float, float]:
    """(IoU, 작은 상자가 큰 상자 안에 든 비율)."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    if inter <= 0 or min(aa, ab) <= 0:
        return 0.0, 0.0
    return inter / (aa + ab - inter), inter / min(aa, ab)


def same_object_groups(run_dir: Path, tracks: dict, cfg: dict | None = None) -> list[dict]:
    """같은 순간에 거의 같은 자리에 겹쳐 잡힌 트랙(같은 물건에 이름표가 두 개 붙은 경우)을 묶는다.

    재등장 연결은 '같은 프레임에 함께 보인 두 트랙은 다른 물건'이라 이런 중복을 못 합친다.
    같은 이름끼리는 cfg['families']의 품목만: 두 트랙이 함께 보인 프레임 중 상자 IoU ≥ iou 또는
    작은 상자가 큰 상자 안에 contain 이상 들어간 프레임이 min_frames 이상이고 함께 보인 프레임의
    min_ratio 이상이면 같은 물건. 이름이 다르면(cross_skip 품목 제외) IoU ≥ cross_iou일 때만 센다.
    반환: [{"tracks": [pid...], "pairs": [{a, b, together, overlapped}]}]
    """
    cfg = {**SAME_OBJECT, **(cfg or {})}
    cross_iou = cfg.get("cross_iou")
    skip = set(cfg.get("cross_skip") or ())

    def kind(ca, cb):
        if ca == cb:
            return "same" if ca in cfg["families"] else None
        if cross_iou is None or ca in skip or cb in skip:
            return None
        return "cross"

    fam = {
        p
        for p, t in tracks.items()
        if t["class"] in cfg["families"] or (cross_iou is not None and t["class"] not in skip)
    }
    if len(fam) < 2:
        return []
    tid2pid = {}
    for p in fam:
        for t in str(tracks[p]["row"].get("track_ids", "")).split(";"):
            if t.strip():
                tid2pid[int(t)] = p
    together, hit = Counter(), Counter()
    with open(run_dir / "frames.jsonl", encoding="utf-8") as f:
        for line in f:
            fr = json.loads(line)
            boxes = {}
            for d in fr.get("detections") or []:
                p = tid2pid.get(d.get("track_id"))
                if p is not None and p not in boxes:
                    boxes[p] = [float(v) for v in d["box_xyxy"]]
            ps = sorted(boxes)
            for i, a in enumerate(ps):
                for b in ps[i + 1 :]:
                    k = kind(tracks[a]["class"], tracks[b]["class"])
                    if k is None:
                        continue
                    together[(a, b)] += 1
                    iou, contain = _box_overlap(boxes[a], boxes[b])
                    if (k == "same" and (iou >= cfg["iou"] or contain >= cfg["contain"])) or (
                        k == "cross" and iou >= cross_iou
                    ):
                        hit[(a, b)] += 1
    pairs = [
        (a, b)
        for (a, b), n in together.items()
        if hit[(a, b)] >= cfg["min_frames"] and hit[(a, b)] / n >= cfg["min_ratio"]
    ]
    parent = {p: p for p in fam}

    def find(x):
        while parent[x] != x:
            x = parent[x]
        return x

    for a, b in pairs:
        parent[find(b)] = find(a)
    comps = defaultdict(list)
    for p in fam:
        comps[find(p)].append(p)
    out = []
    for ms in comps.values():
        if len(ms) > 1:
            ms = sorted(ms)
            out.append(
                {
                    "tracks": ms,
                    "pairs": [
                        {"a": a, "b": b, "together": together[(a, b)],
                         "overlapped": hit[(a, b)],
                         "rule": kind(tracks[a]["class"], tracks[b]["class"])}
                        for a, b in pairs
                        if a in ms and b in ms
                    ],
                }
            )
    return out


def embedding_relink(
    run_dir: Path, E: dict, thr: float, out_dir: Path, method: str
) -> list[dict]:
    items = read_csv(run_dir / "items.csv")
    feats = np.load(run_dir / "track_features.npz")
    tracks = {
        r["pred_item_id"]: {
            "class": RELINK_CLASS.get(r["category"], r["category"]),
            "frames": feats[f"{r['pred_item_id']}__frames"].tolist(),
            "row": r,
        }
        for r in items
    }
    # 1) 같은 순간 겹친 이름표(예: 한 모니터에 monitor·television)를 먼저 한 물건으로 묶는다.
    #    묶인 트랙들은 재등장 연결에서 '프레임을 합친 트랙 하나'로 다룬다.
    same = same_object_groups(run_dir, tracks)
    rep = {p: g["tracks"][0] for g in same for p in g["tracks"]}
    super_tracks, E2 = {}, {}
    for p, t in tracks.items():
        k = rep.get(p, p)
        s = super_tracks.setdefault(k, {"class": t["class"], "frames": set(), "row": t["row"]})
        s["frames"].update(t["frames"])
    for k, s in super_tracks.items():
        s["frames"] = sorted(s["frames"])
        zs = [E[p] for p in tracks if rep.get(p, p) == k and p in E]
        if zs:
            z = np.mean(zs, axis=0)
            E2[k] = z / max(float(np.linalg.norm(z)), 1e-12)

    def ok(a, b):
        if a not in E2 or b not in E2:
            return None
        s = float(E2[a] @ E2[b])
        return s if s >= thr else None

    # 2) 재등장 연결(시간이 겹치지 않는 트랙끼리 외형 유사도로)
    smap = group_tracks(super_tracks, ok)
    gmap = {p: smap[rep.get(p, p)] for p in tracks}
    groups = defaultdict(list)
    for t, g in gmap.items():
        groups[g].append(t)
    out, gi = [], 0
    for g, ts in sorted(
        groups.items(),
        key=lambda kv: min(float(tracks[t]["row"]["first_time_sec"]) for t in kv[1]),
    ):
        rows = [
            tracks[t]["row"]
            for t in sorted(ts, key=lambda t: float(tracks[t]["row"]["first_time_sec"]))
        ]
        if len(rows) == 1:
            gid = rows[0]["pred_item_id"]
        else:
            gi += 1
            gid = f"G{gi:05d}"
        nf = [int(r["n_frames"]) for r in rows]
        best = max(rows, key=lambda r: float(r["max_conf"]))
        head = FAMILY_NAME.get(RELINK_CLASS.get(best["category"], best["category"]))
        fams = Counter()
        for r, n in zip(rows, nf):
            fams[RELINK_CLASS.get(r["category"], r["category"])] += n
        if head is None and len(fams) > 1:
            # 이름이 다른 이름표를 합친 묶음: 더 오래 보인 이름을 쓴다(잠깐 붙은 오답 이름 대신)
            top = fams.most_common(1)[0][0]
            head = max(
                (r for r in rows if RELINK_CLASS.get(r["category"], r["category"]) == top),
                key=lambda r: float(r["max_conf"]),
            )["category"]
        named = [r for r in rows if r["category"] == head]
        name = max(named, key=lambda r: float(r["max_conf"])) if named else best
        out.append(
            {
                **best,
                **{k: name[k] for k in ("category", "category_ko", "model_class") if k in name},
                "pred_item_id": gid,
                "status": "confirmed"
                if any(r["status"] == "confirmed" for r in rows)
                else "needs_review",
                "n_frames": sum(nf),
                "mean_conf": round(
                    sum(float(r["mean_conf"]) * n for r, n in zip(rows, nf))
                    / max(1, sum(nf)),
                    4,
                ),
                "first_time_sec": min(float(r["first_time_sec"]) for r in rows),
                "last_time_sec": max(float(r["last_time_sec"]) for r in rows),
                "rep_images": ";".join(
                    r["rep_images"] for r in rows if r["rep_images"]
                ),
                "track_ids": ";".join(r["track_ids"] for r in rows),
                "track_n_frames": ";".join(map(str, nf)),
                "note": (
                    f"{method} 임베딩 재등장 연결(코사인≥{thr:.2f}): "
                    + "+".join(r["pred_item_id"] for r in rows)
                    + (
                        " (같은 순간 겹친 이름표 합침 포함)"
                        if any(t in rep for t in ts)
                        else ""
                    )
                )
                if len(rows) > 1
                else "",
            }
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "items.csv", out, ITEM_FIELDS)
    rule = {**SAME_OBJECT, "families": sorted(SAME_OBJECT["families"]),
            "cross_skip": sorted(SAME_OBJECT["cross_skip"])}
    write_json(out_dir / "same_object_merges.json", {"rule": rule, "groups": same})
    return out


def _rep_detection(run_dir: Path, rows: list[dict]) -> dict:
    """대표 프레임의 박스·마스크 다각형을 frames.jsonl에서 찾는다."""
    want = {}
    for r in rows:
        tids = [int(x) for x in r["track_ids"].split(";") if x]
        want[(int(r["rep_frame_idx"]), tuple(tids))] = r["pred_item_id"]
    by_frame = defaultdict(list)
    for (f, tids), pid in want.items():
        by_frame[f].append((set(tids), pid))
    found = {}
    with open(run_dir / "frames.jsonl", encoding="utf-8") as fh:
        for line in fh:
            d = json.loads(line)
            if d["frame_idx"] not in by_frame:
                continue
            for tids, pid in by_frame[d["frame_idx"]]:
                cands = [x for x in d["detections"] if x["track_id"] in tids]
                if cands:
                    x = max(cands, key=lambda z: z["conf"])
                    found[pid] = {
                        "frame_idx": d["frame_idx"],
                        "box_xyxy": x["box_xyxy"],
                        "polygons": x["mask_polygons"],
                        "conf": x["conf"],
                    }
    return found


def build_item_json(
    *,
    run_dir: Path,
    items_csv: Path,
    video_id: str,
    model_label: str,
    emb_ref: str | None,
    emb_keys: dict | None,
    out_path: Path,
    damage: dict | None = None,
    rel_base: str = "",
    builtin: dict | None = None,
    supplement: dict | None = None,
    supplement_rel: str = "supplement",
) -> dict:
    """rel_base: 결과 폴더 기준 영상 실행 폴더 경로(예: 'video/B1/B1') — 이미지 경로를 결과 압축
    안에서 열 수 있게.
    supplement: supplement.build_supplement 결과. 보충 후보는 우리 모델 후보 뒤에 붙고
    source='yoloe_supplement'. supplement_rel: 보충 결과 폴더(대표 사진 경로 앞에 붙음).
    """
    rows = [
        r for r in read_csv(items_csv) if r["status"] in ("confirmed", "needs_review")
    ]
    unit_of = (builtin or {}).get("item_to_unit", {})
    excluded = [
        {
            "source_item_id": r["pred_item_id"],
            "builtin_unit_id": unit_of[r["pred_item_id"]],
            "class_name": r["category"],
            "status": r["status"],
            "confidence": float(r["mean_conf"]),
            "first_seen_timestamp": float(r["first_time_sec"]),
            "last_seen_timestamp": float(r["last_time_sec"]),
            "representative_image": (f"{rel_base}/" if rel_base else "")
            + (r["rep_images"].split(";") or [""])[0],
            "linked_tracking_ids": [int(x) for x in r["track_ids"].split(";") if x],
            "reason": "같은 종류 수납 가구가 여러 개 맞닿아 늘어선 장면이 이어짐(붙박이 의심)",
        }
        for r in rows
        if r["pred_item_id"] in unit_of
    ]
    rows = [r for r in rows if r["pred_item_id"] not in unit_of]
    # 구조물(문 등, taxonomy item: false)은 옮길 물건이 아니므로 목록에서 빼서 따로 적는다(max5).
    from .taxonomy import load_taxonomy

    non_item = load_taxonomy().non_item_codes
    structure = [
        {
            "source_item_id": r["pred_item_id"],
            "class_name": r["category"],
            "status": r["status"],
            "confidence": float(r["mean_conf"]),
            "first_seen_timestamp": float(r["first_time_sec"]),
            "last_seen_timestamp": float(r["last_time_sec"]),
            "reason": "구조물(이사 목록 제외 품목)",
        }
        for r in rows
        if r["category"] in non_item
    ]
    rows = [r for r in rows if r["category"] not in non_item]
    reps = _rep_detection(run_dir, rows)
    items = []
    for k, r in enumerate(rows, 1):
        tids = [int(x) for x in r["track_ids"].split(";") if x]
        rep = reps.get(r["pred_item_id"], {})
        review, reasons = r["status"] == "needs_review", []
        if review:
            reasons.append("짧거나 신뢰도 낮은 트랙(확인 필요)")
        if "확인 필요" in (r.get("note") or ""):
            review = True
            reasons.append("재등장 동일 물품 여부 확인 필요")
        dmg = (damage or {}).get(r["pred_item_id"])
        items.append(
            {
                "item_id": f"{video_id}_I{k:04d}",
                "source_item_id": r["pred_item_id"],
                "tracking_id": tids[0] if tids else None,
                "linked_tracking_ids": tids,
                "class_name": r["category"],
                "class_name_ko": DISPLAY_KO.get(r["category"], r.get("category_ko")),
                "display_category": RELINK_CLASS.get(r["category"], r["category"]),
                "model_class": r["model_class"],
                "confidence": float(r["mean_conf"]),
                "status": r["status"],
                "first_seen_timestamp": float(r["first_time_sec"]),
                "last_seen_timestamp": float(r["last_time_sec"]),
                "representative_image": (f"{rel_base}/" if rel_base else "")
                + (r["rep_images"].split(";") or [""])[0],
                "bounding_box": {
                    "frame_idx": rep.get("frame_idx"),
                    "xyxy": rep.get("box_xyxy"),
                    "coordinate_system": "회전 적용 후 원본 해상도 픽셀",
                },
                "segmentation_mask": {
                    "format": "polygons_xy",
                    "polygons": rep.get("polygons"),
                },
                "reid_embedding_reference": {
                    "file": emb_ref,
                    "key": (emb_keys or {}).get(r["pred_item_id"]),
                }
                if emb_ref
                else None,
                "matched_item_id": None,
                "matching_confidence": None,
                "missing_status": "not_evaluated",
                "damage_status": "not_comparable",
                "damage_type": dmg.get("type") if dmg else None,
                "damage_region": dmg.get("region") if dmg else None,
                "damage_confidence": dmg.get("confidence") if dmg else None,
                "damage_note": dmg.get("note")
                if dmg
                else "이사 전후 쌍이 없어 상태 비교 불가",
                "dimensions_cm": None,
                "volume_liter": None,
                "box_fit_60x40x40": "unknown",
                "box_fit_reason": "치수 추정(Depth) 모듈 미구현 — 판단 보류",
                "review_required": review,
                "review_reason": "; ".join(reasons),
            }
        )
    for sp in (supplement or {}).get("items", []):
        rep_img = f"{supplement_rel}/{sp['rep_dir']}/rep1_frame.jpg"
        if sp["source_item_id"] in unit_of:
            excluded.append(
                {
                    "source_item_id": sp["source_item_id"],
                    "builtin_unit_id": unit_of[sp["source_item_id"]],
                    "class_name": sp["class_name"],
                    "status": sp["status"],
                    "confidence": sp["confidence"],
                    "first_seen_timestamp": sp["first_seen_timestamp"],
                    "last_seen_timestamp": sp["last_seen_timestamp"],
                    "representative_image": rep_img,
                    "linked_tracking_ids": [],
                    "source": "yoloe_supplement",
                    "reason": "주방 단서(싱크대·가스레인지·조리대)에 붙어 있거나 수납 줄에 속함"
                    "(붙박이 의심)",
                }
            )
            continue
        items.append(
            {
                "item_id": f"{video_id}_I{len(items) + 1:04d}",
                "source_item_id": sp["source_item_id"],
                "source": "yoloe_supplement",
                "tracking_id": None,
                "linked_tracking_ids": [],
                "class_name": sp["class_name"],
                "class_name_ko": sp["class_name_ko"],
                "display_category": sp["class_name"],
                "model_class": sp["model_class"],
                "confidence": sp["confidence"],
                "status": sp["status"],
                "first_seen_timestamp": sp["first_seen_timestamp"],
                "last_seen_timestamp": sp["last_seen_timestamp"],
                "representative_image": rep_img,
                "bounding_box": {
                    "frame_idx": sp["best_frame_idx"],
                    "xyxy": sp["box_xyxy"],
                    "coordinate_system": "회전 적용 후 원본 해상도 픽셀",
                },
                "segmentation_mask": {
                    "format": "polygons_xy",
                    "polygons": [sp["mask_polygon"]]
                    if sp.get("mask_polygon")
                    else None,
                },
                "reid_embedding_reference": None,
                "matched_item_id": None,
                "matching_confidence": None,
                "missing_status": "not_evaluated",
                "damage_status": "not_comparable",
                "damage_type": None,
                "damage_region": None,
                "damage_confidence": None,
                "damage_note": "보충 탐지 후보는 손상 검사를 하지 않음",
                "dimensions_cm": None,
                "volume_liter": None,
                "box_fit_60x40x40": "unknown",
                "box_fit_reason": "치수 추정(Depth) 모듈 미구현 — 판단 보류",
                "review_required": True,
                "review_reason": "보충 탐지(YOLOE 단어 프롬프트) 후보 — "
                                 "재등장 연결 없음, 사람 확인 필요",
            }
        )
    doc = {
        "schema": SCHEMA_VERSION,
        "video_id": video_id,
        "model": model_label,
        "n_items": len(items),
        "n_auto_confirmed": sum(1 for i in items if i["status"] == "confirmed"),
        "class_counts_confirmed": dict(
            Counter(i["class_name"] for i in items if i["status"] == "confirmed")
        ),
        "items": items,
        "n_supplement_items": sum(
            1 for i in items if i.get("source") == "yoloe_supplement"
        ),
        "n_excluded_builtin": len(excluded),
        "excluded_builtin": excluded,
        "n_excluded_structure": len(structure),
        "excluded_structure": structure,
        "builtin_units": [
            {
                "unit_id": u["unit_id"],
                "items": u["items"],
                "note": "붙박이 묶음으로 보고 이사 목록에서 뺐음. "
                        "옮길 가구라면 사용자가 되살려야 함",
            }
            for u in (builtin or {}).get("units", [])
        ],
        "notes": [
            "정답 물품 목록이 없어 이 영상의 정확도는 미측정(검수표로 사람이 확인)",
            "missing_status는 이사 후 영상과 비교해야 결정됨 (compare_moves.py)",
        ],
    }
    write_json(out_path, doc)
    return doc
