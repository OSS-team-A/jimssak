"""AI 1 추론 결과(frames.jsonl + 재등장 연결 items.csv) → AI 2 측정 입력(VideoInput) 변환.

AI 2와 합의한 규칙 (2026-11-26)
① 회전·해상도
   - pixel_rotation_ccw = 0 (AI 1 좌표는 이미 회전 적용 후 표시 방향 기준. AI 2도 읽을 때 자동 회전)
   - annotation_size_px = 회전 적용 후 [가로, 세로]. 긴 변이 1920을 넘으면 긴 변=1920이 되게 배율을
   구해
     박스·마스크 좌표와 annotation_size_px를 함께 줄인다(영상은 그대로).
② 측정 단위 = 재등장 연결 그룹 ID
   - 자동 병합(임계값 이상, 같은 프레임에 함께 보인 트랙은 병합 안 함)된 것만 한 ID로 묶는다.
   - 임계값 바로 아래 '제안' 쌍은 묶지 않고 extra.link_suggestions 에 따로 적는다.
   - confidences 키도 그룹 ID, 값 = 구성 트랙 평균 conf의 평균.
③ 마스크 여러 조각
   - 조각 1개 → mask_polygon_px, 2개 이상 → 모든 조각을 합친 mask_rle(행 우선, 배경부터,
   합계=가로×세로).
     둘 중 하나만 넣는다.
   - complete=false: 박스가 화면 가장자리에 닿음(잘림), 마스크가 2조각 이상(가림으로 갈라짐),
     다른 물체 마스크가 이 물체 박스의 일정 비율 이상을 덮음(가림 의심). 이유는
     extra.incomplete_reasons.
④ 붙박이장 의심
   - 같은 종류의 수납 가구(cabinet·drawer_chest·wardrobe·bookshelf) 3개 이상이 한 프레임에서
     가로·세로로 맞닿아 늘어선 장면이 여러 프레임 나오면 그 그룹들에 review code
     'builtin_suspect'. 규칙은 builtin.py(상·하부장이 한 화면에 같이 있어도 줄별로 찾음).
     11-26 합의는 '표시만'이었으나 2026-12-01 사용자 결정으로 붙박이 묶음 그룹은 측정 입력에서
     뺀다(exclude_builtin, 기본 켬). 뺀 그룹은 extra.excluded_builtin, 묶음은 extra.builtin_units.
     exclude_builtin=False면 예전처럼 review_codes에 'builtin_suspect'만 단다.

출력은 팀 레포 규격(ai/measurement/moving_contract.py)과 같은 모양의 dict다. 이 모듈은 팀 레포
코드를
import하지 않으므로 GPU 서버에서도 그대로 돈다. 규격 검증은 tests/test_ai2_adapter.py가 팀 레포
클래스로 한다.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .builtin import DEFAULTS as BUILTIN_DEFAULTS
from .builtin import STORAGE, find_builtin_units
from .common import read_csv, read_json, write_json

DEFAULTS = {
    "max_side": 1920,
    # AI 1이 needs_review(짧거나 낮은 신뢰)로 둔 그룹도 보낸다(2026-12-01 사용자 결정).
    # 빼면 책상·책상 의자·테이블이 목록에서 사라졌다. 팀 어댑터(ai1_adapter.LISTED)도 함께 보낸다.
    # 보낸 needs_review 그룹은 extra.ai1_needs_review에 남는다.
    "include_needs_review": True,
    # 보내는 needs_review 그룹 중 아래는 거른다(2026-12-02 사용자 결정, 영상 3개로만 확인).
    # - drop_storage: 수납 가구 종류(cabinet 등) → 붙박이장 문짝 한 짝인 경우가 많음
    # - min_area_frac: 가장 크게 잡힌 프레임에서도 상자가 화면의 이 비율 미만 → 인터폰·바구니 등
    # 거른 그룹은 extra.dropped_needs_review에 남는다. confirmed 그룹에는 쓰지 않는다.
    "review_filter": {"drop_storage": True, "min_area_frac": 0.02},
    # 붙박이 묶음(builtin.py)에 든 그룹은 측정 입력에서 뺀다(2026-12-01 사용자 결정. 11-26 합의는
    # '표시만'이었으나 팀 분석기가 표시를 결과에 반영하지 않아 주방장 문짝이 이사 물품으로 나옴).
    # 뺀 그룹은 extra.excluded_builtin에 남는다. False로 두면 예전처럼 builtin_suspect 표시만.
    "exclude_builtin": True,
    # 이 품목으로 잡힌 그룹은 주방 붙박이 가전으로 보고 뺀다(2026-12-03 사용자 확인).
    # 국내 원룸에서 oven·dishwasher로 잡힌 것은 붙박이 오븐, 조리대의 인덕션·가스레인지,
    # 조리대 밑 세탁기였다(모델에 인덕션·세탁기 품목이 없음). 뺀 그룹은 extra.excluded_builtin에
    # 이유 kitchen_builtin_appliance로 남는다.
    "kitchen_builtin_labels": ["oven", "dishwasher"],
    # 이 품목은 이사 목록(가구·가전)에 넣지 않는다(2026-12-03 사용자 결정: 상자는 가구가 아님.
    # 시연 영상에서 선반 위 우유갑·종이팩이 상자로 잡힘). 뺀 그룹은 extra.dropped_labels.
    "drop_labels": ["box"],
    # 이 품목이 거의 모든 프레임에서 화면 맨 위에 붙어 있고 화면 위쪽에서 끝나면 천장 조명으로 보고
    # 뺀다(2026-12-03 사용자 확인: 시연 영상·다른 방 영상에서 천장 조명판이 '조명·스탠드'로 잡힘.
    # 바닥·책상 스탠드는 이렇게 잡힌 적 없음).
    # 뺀 그룹은 extra.dropped_labels에 이유 ceiling_fixture로 남는다.
    "ceiling_labels": ["lamp"],
    "ceiling_rule": {"top_touch_frac": 0.8, "max_bottom_frac": 0.25},
    "edge_margin_px": 3,  # 원본 px. 박스가 가장자리에서 이 안이면 '잘림'
    "occluder_cover": 0.15,  # 다른 물체 마스크가 이 물체 박스 면적의 15% 이상을 덮으면 '가림 의심'
    "min_piece_area_px": 50,  # 이보다 작은 조각은 노이즈로 보고 무시(원본 px)
    "suggest_margin": 0.10,  # 재등장 임계값 - 0.10 ~ 임계값 미만 = 제안
    # AI 2 측정 단계는 영상당 표시 프레임을 180장까지만 받는다(moving_video.MAX_KEYFRAMES).
    # 팀 어댑터(ai/service/ai1_adapter.py)와 같이 물건마다 최대 8장을 고르게, 전체 100장 이하로
    #   보낸다.
    # 나머지 프레임은 측정 단계가 카메라 추적에 쓴다.
    "views_per_item": 8,
    "max_annotated_frames": 100,
    "builtin": dict(BUILTIN_DEFAULTS),  # 붙박이 묶음 규칙(builtin.py)
}


def rle_row_major(mask: np.ndarray) -> list[int]:
    """bool 마스크 → [배경 길이, 전경 길이, 배경 길이, ...] (행 우선). 첫 값은 0일 수 있다."""
    flat = mask.reshape(-1).astype(np.int8)
    change = np.flatnonzero(np.diff(flat)) + 1
    bounds = np.concatenate([[0], change, [flat.size]])
    runs = np.diff(bounds).tolist()
    if flat[0] == 1:
        runs = [0] + runs
    return [int(x) for x in runs]


def _pieces(polys, min_area):
    import cv2

    out = []
    for p in polys or []:
        a = np.asarray(p, np.float64).reshape(-1, 2)
        if len(a) >= 3 and abs(cv2.contourArea(a.astype(np.float32))) >= min_area:
            out.append(a)
    return out


def _scale_pts(a: np.ndarray, s: float, W: int, H: int) -> list[tuple[float, float]]:
    b = a * s
    b[:, 0] = np.clip(b[:, 0], 0, W - 0.01)
    b[:, 1] = np.clip(b[:, 1], 0, H - 0.01)
    return [(round(float(x), 2), round(float(y), 2)) for x, y in b]


def select_views(views: list[dict], area: dict, per_item: int, max_frames: int) -> list[dict]:
    """물건(track_id)마다 등장 구간을 per_item개 구간으로 나눠 구간마다 1장씩 고른다.
    구간 안에서는 잘리거나 가리지 않은(complete) 것, 그다음 마스크가 큰 것을 고른다.
    고른 프레임 종류가 max_frames를 넘으면 물건당 장수를 줄인다(최소 1장)."""
    by_item = defaultdict(list)
    for v in views:
        by_item[v["track_id"]].append(v)
    if not by_item:
        return []
    k = max(1, min(per_item, max_frames // len(by_item)))
    while True:
        out = []
        for _, vs in sorted(by_item.items()):
            vs = sorted(vs, key=lambda v: v["frame_index"])
            if len(vs) > k:
                parts = np.array_split(np.arange(len(vs)), k)
                vs = [
                    max(
                        (vs[i] for i in part),
                        key=lambda v: (
                            v["complete"],
                            area.get((v["frame_index"], v["track_id"]), 0.0),
                        ),
                    )
                    for part in parts
                ]
            out += vs
        if len({v["frame_index"] for v in out}) <= max_frames or k == 1:
            return sorted(out, key=lambda v: (v["frame_index"], v["track_id"]))
        k -= 1


def _link_suggestions(items_base, groups_of_track, emb_path, thr, margin) -> list[dict]:
    """임계값 바로 아래(같은 종류, 시간 안 겹침) 쌍 — 묶지 않고 목록만."""
    if not emb_path or not Path(emb_path).is_file() or thr is None:
        return []
    Z = np.load(emb_path)
    rows = {r["pred_item_id"]: r for r in items_base}
    ids = [k for k in rows if k in Z.files]
    out = []
    for i, a in enumerate(ids):
        for b in ids[i + 1 :]:
            A, B = rows[a], rows[b]
            if A["category"] != B["category"]:
                continue
            if not (
                int(A["last_frame"]) < int(B["first_frame"])
                or int(B["last_frame"]) < int(A["first_frame"])
            ):
                continue
            s = float(Z[a] @ Z[b])
            ga, gb = groups_of_track.get(a), groups_of_track.get(b)
            if thr - margin <= s < thr and ga != gb:
                out.append(
                    {
                        "group_a": ga,
                        "group_b": gb,
                        "track_a": a,
                        "track_b": b,
                        "category": A["category"],
                        "similarity": round(s, 4),
                        "threshold": thr,
                    }
                )
    return sorted(out, key=lambda r: -r["similarity"])


def _ceiling_groups(frames_jsonl: Path, tid2g: dict, candidates: set, height: float,
                    margin: float, rule: dict) -> list[str]:
    """후보 중 거의 늘 화면 맨 위에 붙어 있고 화면 위쪽에서 끝나는 그룹(천장 조명) → [group]."""
    if not candidates or not rule:
        return []
    seen, on_top = defaultdict(int), defaultdict(int)
    with open(frames_jsonl, encoding="utf-8") as f:
        for line in f:
            for d in json.loads(line)["detections"]:
                g = tid2g.get(d.get("track_id"))
                if g in candidates:
                    _, y1, _, y2 = d["box_xyxy"]
                    seen[g] += 1
                    on_top[g] += y1 <= margin and y2 <= float(rule["max_bottom_frac"]) * height
    return sorted(g for g in candidates
                  if seen[g] and on_top[g] / seen[g] >= float(rule["top_touch_frac"]))


def _filter_needs_review(
    frames_jsonl: Path,
    tid2g: dict,
    keep_g: set,
    gstatus: dict,
    gcat: dict,
    frame_area: float,
    rule: dict | None,
) -> list[dict]:
    """보낼 needs_review 그룹 중 거를 것 → [{group, category, reason, max_area_frac}]."""
    rule = rule or {}
    low = {g for g in keep_g if gstatus.get(g) != "confirmed"}
    if not low or not rule:
        return []
    biggest = defaultdict(float)  # 그룹 → 가장 크게 잡힌 상자 면적
    with open(frames_jsonl, encoding="utf-8") as f:
        for line in f:
            for d in json.loads(line)["detections"]:
                g = tid2g.get(d.get("track_id"))
                if g in low:
                    x1, y1, x2, y2 = d["box_xyxy"]
                    biggest[g] = max(biggest[g], (x2 - x1) * (y2 - y1))
    out = []
    for g in sorted(low):
        frac = biggest[g] / max(1.0, frame_area)
        if rule.get("drop_storage") and gcat.get(g) in STORAGE:
            reason = "storage_maybe_builtin"
        elif frac < float(rule.get("min_area_frac") or 0):
            reason = "too_small"
        else:
            continue
        out.append({"group": g, "category": gcat.get(g), "reason": reason,
                    "max_area_frac": round(frac, 4)})
    return out


def build_measurement_input(
    run_dir: Path,
    relink_items_csv: Path,
    video_id: str,
    cfg: dict | None = None,
    embeddings_npz: Path | None = None,
    relink_threshold: float | None = None,
) -> dict:
    """반환: {"video_input": VideoInput 모양 dict, "confidences": {...}, "extra": {...}}"""
    import cv2

    cfg = {**DEFAULTS, **(cfg or {})}
    run_dir = Path(run_dir)
    man = read_json(run_dir / "run_manifest.json")
    W0, H0 = int(man["video"]["decoded_width"]), int(man["video"]["decoded_height"])
    s = min(1.0, cfg["max_side"] / max(W0, H0))
    W, H = max(1, round(W0 * s)), max(1, round(H0 * s))

    base = {r["pred_item_id"]: r for r in read_csv(run_dir / "items.csv")}
    group_rows = read_csv(relink_items_csv)
    tid2g, gstatus, gtracks = {}, {}, {}
    pid2g = {}
    for g in group_rows:
        tids = [int(x) for x in str(g["track_ids"]).split(";") if x]
        gtracks[g["pred_item_id"]] = tids
        gstatus[g["pred_item_id"]] = g["status"]
        for t in tids:
            tid2g[t] = g["pred_item_id"]
    for pid, r in base.items():
        for t in [int(x) for x in str(r["track_ids"]).split(";") if x]:
            if t in tid2g:
                pid2g[pid] = tid2g[t]
    from .taxonomy import load_taxonomy

    non_item = load_taxonomy().non_item_codes  # 구조물(문 등)은 AI 2에 보내지 않음(max5)
    gcat = {g["pred_item_id"]: g.get("category", "") for g in group_rows}
    keep_g = {
        g
        for g, st in gstatus.items()
        if (st == "confirmed" or cfg["include_needs_review"])
        and gcat.get(g) not in non_item
    }
    # 붙박이 판정은 '확인 필요' 그룹까지 모두 넣고 본다(문짝 하나가 낮은 확신도여도 줄은 줄이다)
    bi = find_builtin_units(run_dir / "frames.jsonl", tid2g, cfg["builtin"])
    excluded_builtin = []
    if cfg["exclude_builtin"]:  # 2026-12-01 사용자 결정: 붙박이 묶음은 측정·목록에 보내지 않음
        excluded_builtin = sorted(g for g in bi["item_to_unit"] if g in keep_g)
        kitchen = set(cfg.get("kitchen_builtin_labels") or ())
        for g in sorted(keep_g - set(excluded_builtin)):
            if gcat.get(g) in kitchen:
                excluded_builtin.append(g)
                bi["reasons"].setdefault(g, []).append("kitchen_builtin_appliance")
        keep_g -= set(excluded_builtin)
    dropped_review = _filter_needs_review(
        run_dir / "frames.jsonl", tid2g, keep_g, gstatus, gcat, W0 * H0, cfg["review_filter"]
    )
    keep_g -= {d["group"] for d in dropped_review}
    dropped_labels = [{"group": g, "category": gcat.get(g), "reason": "not_furniture"}
                      for g in sorted(keep_g)
                      if gcat.get(g) in set(cfg.get("drop_labels") or ())]
    keep_g -= {d["group"] for d in dropped_labels}
    ceiling = _ceiling_groups(
        run_dir / "frames.jsonl", tid2g,
        {g for g in keep_g if gcat.get(g) in set(cfg.get("ceiling_labels") or ())},
        H0, cfg["edge_margin_px"], cfg.get("ceiling_rule") or {},
    )
    dropped_labels += [{"group": g, "category": gcat.get(g), "reason": "ceiling_fixture"}
                       for g in ceiling]
    keep_g -= set(ceiling)

    views, reasons, mask_area = [], defaultdict(list), {}
    stats = defaultdict(int)
    with open(run_dir / "frames.jsonl", encoding="utf-8") as f:
        for line in f:
            fr = json.loads(line)
            fi = int(fr["frame_idx"])
            dets = []
            for d in fr["detections"]:
                g = tid2g.get(d.get("track_id"))
                if g is None:
                    stats["skipped_no_track_or_item"] += 1
                    continue
                if g not in keep_g:
                    stats[
                        "skipped_builtin" if g in excluded_builtin else "skipped_not_sent"
                    ] += 1
                    continue
                dets.append(
                    {
                        "g": g,
                        # 그룹에 정한 이름으로 보낸다. AI 2는 첫 장면의 이름을 쓰므로 프레임마다
                        # 이름이 갈리면(예: 거울 그룹에 전자레인지 장면) 목록 이름이 달라질 수 있다
                        "label": gcat.get(g) or d["category"],
                        "conf": float(d["conf"]),
                        "box": [float(v) for v in d["box_xyxy"]],
                        "pieces": _pieces(
                            d.get("mask_polygons"), cfg["min_piece_area_px"]
                        ),
                    }
                )
            # 같은 그룹이 한 프레임에 둘 이상이면(규칙상 없어야 함) 신뢰도 높은 것만
            best = {}
            for d in dets:
                if d["g"] not in best or d["conf"] > best[d["g"]]["conf"]:
                    if d["g"] in best:
                        stats["dropped_duplicate_group_in_frame"] += 1
                    best[d["g"]] = d
            dets = list(best.values())
            # 가림 의심용 전체 마스크(원본 해상도의 1/4로 근사 계산)
            q = 4
            fullm = []
            for d in dets:
                m = np.zeros((H0 // q + 1, W0 // q + 1), np.uint8)
                if d["pieces"]:
                    cv2.fillPoly(m, [(p / q).astype(np.int32) for p in d["pieces"]], 1)
                fullm.append(m.astype(bool))
            for k, d in enumerate(dets):
                x1, y1, x2, y2 = d["box"]
                why = []
                mg = cfg["edge_margin_px"]
                if x1 <= mg or y1 <= mg or x2 >= W0 - mg or y2 >= H0 - mg:
                    why.append("touches_frame_edge")
                if len(d["pieces"]) >= 2:
                    why.append("mask_split_into_pieces")
                bx1, by1, bx2, by2 = (
                    int(x1 // q),
                    int(y1 // q),
                    int(np.ceil(x2 / q)),
                    int(np.ceil(y2 / q)),
                )
                area = max(1, (bx2 - bx1) * (by2 - by1))
                own = fullm[k][by1:by2, bx1:bx2]
                for j, om in enumerate(fullm):
                    if (
                        j != k
                        and (om[by1:by2, bx1:bx2] & ~own).sum() / area
                        >= cfg["occluder_cover"]
                    ):
                        why.append("overlapped_by_other_object")
                        break
                bb = [
                    min(max(0.0, v * s), lim) for v, lim in zip(d["box"], (W, H, W, H))
                ]
                if bb[2] - bb[0] < 1e-3 or bb[3] - bb[1] < 1e-3:
                    stats["skipped_degenerate_box"] += 1
                    continue
                v = {
                    "frame_index": fi,
                    "track_id": d["g"],
                    "label": d["label"],
                    "bbox": {
                        "x1": round(bb[0], 2),
                        "y1": round(bb[1], 2),
                        "x2": round(bb[2], 2),
                        "y2": round(bb[3], 2),
                    },
                    "complete": not why,
                }
                if len(d["pieces"]) == 1:
                    v["mask_polygon_px"] = _scale_pts(d["pieces"][0], s, W, H)
                elif len(d["pieces"]) >= 2:
                    m = np.zeros((H, W), np.uint8)
                    cv2.fillPoly(
                        m, [np.round(p * s).astype(np.int32) for p in d["pieces"]], 1
                    )
                    v["mask_rle"] = rle_row_major(m.astype(bool))
                if why:
                    reasons[d["g"]].append({"frame_index": fi, "reasons": why})
                mask_area[(fi, d["g"])] = float(
                    sum(abs(cv2.contourArea(p.astype(np.float32))) for p in d["pieces"])
                )
                views.append(v)
    stats["views_before_selection"] = len(views)
    stats["frames_before_selection"] = len({v["frame_index"] for v in views})
    views = select_views(
        views, mask_area, int(cfg["views_per_item"]), int(cfg["max_annotated_frames"])
    )
    kept = {(v["frame_index"], v["track_id"]) for v in views}
    reasons = {
        g: [r for r in rs if (r["frame_index"], g) in kept] for g, rs in reasons.items()
    }
    reasons = {g: rs for g, rs in reasons.items() if rs}
    for v in views:
        if "mask_polygon_px" in v:
            stats["views_polygon"] += 1
        elif "mask_rle" in v:
            stats["views_rle"] += 1
        else:
            stats["views_box_only"] += 1
    for rs in reasons.values():
        for r in rs:
            for w in r["reasons"]:
                stats[f"incomplete_{w}"] += 1
    stats["views_sent"] = len(views)
    stats["frames_sent"] = len({v["frame_index"] for v in views})
    conf = {}
    for g in keep_g:
        cs = [float(base[p]["mean_conf"]) for p, gg in pid2g.items() if gg == g]
        if cs:
            conf[g] = round(float(np.mean(cs)), 4)
    review = {g: ["builtin_suspect"] for g in sorted(bi["item_to_unit"]) if g in keep_g}
    low = sorted(g for g in keep_g if gstatus.get(g) != "confirmed")
    for g in low:  # AI 1 확신이 낮아 사람이 확인해야 하는 그룹(AI 2 Recognition에 칸이 생기면 전달)
        review.setdefault(g, []).append("ai1_needs_review")
    sugg = _link_suggestions(
        list(base.values()),
        pid2g,
        embeddings_npz,
        relink_threshold,
        cfg["suggest_margin"],
    )
    # 그룹(측정 단위)마다 외형 특징 평균 — 이사 후 비교에서 같은 물건을 짝짓는 데 쓴다
    group_emb = {}
    if embeddings_npz is not None and Path(embeddings_npz).is_file():
        Z = np.load(embeddings_npz)
        members = defaultdict(list)
        for p, g in pid2g.items():
            if g in keep_g and p in Z.files:
                members[g].append(Z[p])
        for g, zs in members.items():
            z = np.mean(zs, axis=0)
            group_emb[g] = [round(float(v), 5) for v in z / max(float(np.linalg.norm(z)), 1e-12)]
    vi = {
        "video_id": video_id,
        "path": str(man["video"]["path"]),
        "annotation_size_px": [W, H],
        "pixel_rotation_ccw": 0,
        "views": views,
    }
    if cfg.get("pose_stride"):  # AI 2 카메라 추적 프레임 간격(크면 빠르고 거칠다)
        vi["pose_stride"] = int(cfg["pose_stride"])
    extra = {
        "schema": "jimssak.ai1_to_ai2.v1",
        "scale_from_original": round(s, 6),
        "original_size_px_after_rotation": [W0, H0],
        "review_codes": review,
        "ai1_needs_review": low,
        # 붙박이로 보고 측정 입력에서 뺀 그룹(옮길 가구였다면 사용자가 되살려야 함)
        "excluded_builtin": [
            {"group": g, "category": gcat.get(g), "unit": bi["item_to_unit"].get(g),
             "reasons": bi["reasons"].get(g, [])}
            for g in excluded_builtin
        ],
        # 확신 낮고 붙박이 수납장·아주 작은 물건이라 보내지 않은 그룹
        "dropped_needs_review": dropped_review,
        # 목록에 넣지 않은 품목: 가구가 아님(drop_labels), 천장 조명(ceiling_labels)
        "dropped_labels": dropped_labels,
        "builtin_units": [
            {**u, "items_sent_to_ai2": [g for g in u["items"] if g in keep_g]}
            for u in bi["units"]
        ],
        "link_suggestions": sugg,
        "group_tracks": {g: gtracks[g] for g in sorted(keep_g)},
        "group_embeddings": group_emb,
        "incomplete_reasons": dict(reasons),
        "stats": dict(stats),
        "rules": {k: v for k, v in cfg.items()},
        "video_sha256": man["video"].get("sha256"),
    }
    return {"video_input": vi, "confidences": conf, "extra": extra}


def write_job(out_dir: Path, res: dict) -> dict:
    """AI 2가 바로 쓸 수 있는 파일 2개: MeasurementJob(--prepared-job용) + 부가 정보."""
    out_dir = Path(out_dir)
    write_json(out_dir / "ai2_measurement_job.json", {"videos": [res["video_input"]]})
    write_json(
        out_dir / "ai2_recognition_extra.json",
        {"confidences": res["confidences"], **res["extra"]},
    )
    return {
        "views": len(res["video_input"]["views"]),
        "groups": len(res["confidences"]),
        "builtin_suspect": sorted(res["extra"]["review_codes"]),
        "link_suggestions": len(res["extra"]["link_suggestions"]),
        "annotation_size_px": res["video_input"]["annotation_size_px"],
    }
