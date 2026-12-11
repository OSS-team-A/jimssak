"""붙박이(주방 상·하부장 등) 묶음 찾기.

규칙 (학습 없이, 검출 결과의 배치만 본다)
- 한 프레임에서 같은 종류 수납 가구(cabinet·drawer_chest·wardrobe·bookshelf) 박스끼리 '맞닿음'
  그래프를 만든다. 맞닿음 = 두 박스를 (작은 쪽 짧은 변 × touch_ratio)만큼 넓혔을 때 겹침.
  가로·세로 어느 방향이든 되므로, 위 줄(상부장)과 아래 줄(하부장)이 한 화면에 함께 있어도
  줄끼리 섞여 끊기지 않는다(예전 x 정렬 체인 규칙의 한계).
- 연결 요소에 같은 종류가 min_storage개 이상이면 '붙박이 줄'로 본다.
- 붙박이 줄에 맞닿은 빌트인 주방 가전(oven·dishwasher)도 같은 줄에 붙인다.
- 같은 종류 수납 가구가 min_storage_with_appliance개(기본 2)만 맞닿아 있어도, 그 줄에 주방 가전이
  맞닿아 있으면 붙박이 줄로 본다(2026-12-03 실제 방 영상: 하부장 문짝 2개 + 조리대 밑 세탁기).
- 붙박이로 본 수납 가구에 같은 종류 수납 가구가 자기가 보인 프레임의 min_fraction 이상 맞닿아
  있으면 그것도 같은 붙박이로 본다(이유 touches_builtin. 가전이 화면 밖에 있던 프레임 때문에
  줄 비율이 모자라던 옆 문짝).
- 주방 가전(oven·dishwasher)에 맞닿은 수납 가구가 min_frames 프레임 이상, 자기가 보인 프레임의
  appliance_min_fraction 이상이면 붙박이로 본다(이유 touches_kitchen_appliance. 프레임을 건너뛰며
  보면 줄에 함께 잡히는 프레임이 줄어 줄 비율 조건에 못 미치던 하부장).
- 어떤 물품(그룹 ID)이 붙박이 줄에 min_frames 프레임 이상, 그리고 자기가 보인 프레임의
  min_fraction 이상 들어 있으면 붙박이 의심.
- 같은 프레임의 같은 줄에 함께 들어간 물품끼리 한 묶음(unit)으로 합친다 → 문짝 9개가 아니라
  '주방 붙박이 묶음' 1~2개.

- (보충 탐지가 있을 때) 싱크대·가스레인지·조리대·주방 수납장 단서(context) 박스에 맞닿은
  수납 가구·주방 가전·책상이, 보충 탐지를 돌린 프레임 중 min_fraction 이상에서 맞닿아 있으면
  붙박이 의심(이유 kitchen_context). 단서 박스는 context_min_conf 이상만 쓴다.

한계: 같은 수납장 3개를 나란히 둔 이동식 가구(모듈 선반 등)도 걸릴 수 있다. 그래서 지우지 않고
제외 목록으로 옮겨 사용자가 되살릴 수 있게 한다. 영상 1개(주방 상·하부장)로만 확인했다.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

STORAGE = {"cabinet", "drawer_chest", "wardrobe", "bookshelf", "shelf"}
ATTACHABLE = {"oven", "dishwasher"}
CONTEXT_TARGETS = (
    STORAGE | ATTACHABLE | {"desk"}
)  # 주방 단서에 붙어 있으면 붙박이로 볼 품목
DEFAULTS = {
    "min_storage": 3,  # 한 줄로 보려면 같은 종류 수납 가구가 최소 몇 개 맞닿아야 하나
    "min_storage_with_appliance": 2,  # 주방 가전이 맞닿은 줄이면 이 개수로도 붙박이 줄
    # 주방 가전에 맞닿은 프레임 비율 하한(touches_kitchen_appliance)
    "appliance_min_fraction": 0.15,
    "min_frames": 3,  # 그런 장면이 최소 몇 프레임
    "min_fraction": 0.3,  # 그 물품이 보인 프레임 중 붙박이 줄에 들어간 비율 하한
    "touch_ratio": 0.15,  # 맞닿음 여유 = 작은 박스의 짧은 변 × 이 값
    "context_min_frames": 2,  # 주방 단서에 맞닿은 (보충 탐지) 프레임 최소 수
    "context_min_conf": 0.35,  # 주방 단서 박스 확신도 하한
}


def touches(a, b, ratio: float) -> bool:
    wa, ha = a[2] - a[0], a[3] - a[1]
    wb, hb = b[2] - b[0], b[3] - b[1]
    m = ratio * max(0.0, min(wa, ha, wb, hb))
    return (
        a[0] - m <= b[2] and b[0] - m <= a[2] and a[1] - m <= b[3] and b[1] - m <= a[3]
    )


def _components(idx: list[int], boxes: list, ratio: float) -> list[list[int]]:
    seen, out = set(), []
    for s in idx:
        if s in seen:
            continue
        comp, stack = [], [s]
        seen.add(s)
        while stack:
            i = stack.pop()
            comp.append(i)
            for j in idx:
                if j not in seen and touches(boxes[i], boxes[j], ratio):
                    seen.add(j)
                    stack.append(j)
        out.append(comp)
    return out


def frame_rows(dets: list[dict], cfg: dict | None = None) -> list[list[int]]:
    """한 프레임 검출 목록(각 dict에 label, box) → 붙박이 줄(인덱스 목록)들."""
    cfg = {**DEFAULTS, **(cfg or {})}
    boxes = [d["box"] for d in dets]
    by = defaultdict(list)
    for i, d in enumerate(dets):
        if d["label"] in STORAGE:
            by[d["label"]].append(i)
    rows = []
    attach = [i for i, d in enumerate(dets) if d["label"] in ATTACHABLE]
    low = min(cfg["min_storage"], cfg.get("min_storage_with_appliance") or cfg["min_storage"])
    for idx in by.values():
        if len(idx) < low:
            continue
        for comp in _components(idx, boxes, cfg["touch_ratio"]):
            near_appliance = any(
                touches(boxes[i], boxes[j], cfg["touch_ratio"]) for i in attach for j in comp
            )
            if len(comp) >= cfg["min_storage"] or (len(comp) >= low and near_appliance):
                rows.append(comp)
    for row in rows:
        for i in attach:
            if i not in row and any(
                touches(boxes[i], boxes[j], cfg["touch_ratio"]) for j in row
            ):
                row.append(i)
    return rows


def _read_our_frames(frames_jsonl: Path, track_to_item: dict):
    with open(frames_jsonl, encoding="utf-8") as f:
        for line in f:
            fr = json.loads(line)
            best = {}
            for d in fr["detections"]:
                g = track_to_item.get(d.get("track_id"))
                if g is None:
                    continue
                if g not in best or float(d["conf"]) > best[g]["conf"]:
                    best[g] = {
                        "g": g,
                        "label": d["category"],
                        "conf": float(d["conf"]),
                        "box": [float(v) for v in d["box_xyxy"]],
                    }
            yield int(fr["frame_idx"]), list(best.values())


def find_builtin_units(
    frames_jsonl: Path,
    track_to_item: dict,
    cfg: dict | None = None,
    supplement_frames: dict | None = None,
) -> dict:
    """frames.jsonl + {track_id: 물품 ID} (+ 보충 탐지 프레임) → 붙박이 묶음.

    supplement_frames: {frame_idx: {"items": [{g, label, conf, box}], "context": [{label, conf,
    box}]}} — supplement.py가 만든다. 없으면 줄 규칙만 쓴다.
    반환 {"item_to_unit": {물품: "B001"}, "units": [...], "reasons": {물품: [...]}, "rules": cfg}
    """
    cfg = {**DEFAULTS, **(cfg or {})}
    sup = supplement_frames or {}
    seen = defaultdict(set)  # 물품 → 보인 프레임
    seen_sampled = defaultdict(set)  # 물품 → 보충 탐지를 돌린 프레임 중 보인 프레임
    in_row = defaultdict(set)  # 물품 → 붙박이 줄에 든 프레임
    in_ctx = defaultdict(set)  # 물품 → 주방 단서에 맞닿은 프레임
    groups = []  # 프레임마다 같은 줄/같은 단서에 붙은 물품 집합

    def visit(fi, dets):
        for d in dets:
            seen[d["g"]].add(fi)
        for row in frame_rows(dets, cfg):
            gs = {dets[i]["g"] for i in row}
            for g in gs:
                in_row[g].add(fi)
            groups.append(gs)
        if fi not in sup:
            return
        ctx = [c for c in sup[fi]["context"] if c["conf"] >= cfg["context_min_conf"]]
        for d in dets:
            seen_sampled[d["g"]].add(fi)
        for c in ctx:
            gs = {
                d["g"]
                for d in dets
                if d["label"] in CONTEXT_TARGETS
                and touches(d["box"], c["box"], cfg["touch_ratio"])
            }
            for g in gs:
                in_ctx[g].add(fi)
            if gs:
                groups.append(gs)

    done = set()
    kept = []  # (프레임, 수납 가구 검출) — 붙박이 옆 문짝 찾기용
    for fi, dets in _read_our_frames(frames_jsonl, track_to_item):
        visit(fi, dets + sup.get(fi, {}).get("items", []))
        kept.append((fi, [d for d in dets if d["label"] in STORAGE | ATTACHABLE]))
        done.add(fi)
    for fi in sorted(set(sup) - done):  # 우리 모델 기록이 없는 프레임(보충만 있음)
        visit(fi, list(sup[fi]["items"]))

    reasons = defaultdict(list)
    for g, fs in in_row.items():
        if len(fs) >= cfg["min_frames"] and len(fs) >= cfg["min_fraction"] * len(
            seen[g]
        ):
            reasons[g].append("row")
    for g, fs in in_ctx.items():
        n = len(seen_sampled[g])
        if len(fs) >= cfg["context_min_frames"] and len(fs) >= cfg["min_fraction"] * n:
            reasons[g].append("kitchen_context")
    near_app = defaultdict(set)  # 수납 가구 → 주방 가전에 맞닿은 프레임
    for fi, dets in kept:
        apps = [e for e in dets if e["label"] in ATTACHABLE]
        for d in dets:
            if d["label"] in STORAGE and any(
                touches(d["box"], e["box"], cfg["touch_ratio"]) for e in apps
            ):
                near_app[d["g"]].add(fi)
    for g, fs in near_app.items():
        if g not in reasons and len(fs) >= cfg["min_frames"] and len(fs) >= cfg[
            "appliance_min_fraction"
        ] * len(seen[g]):
            reasons[g].append("touches_kitchen_appliance")
    for _ in range(2):  # 붙박이에 맞닿은 같은 종류 수납 가구(옆 문짝)
        hits = defaultdict(set)
        for fi, dets in kept:
            for d in dets:
                if d["g"] in reasons or d["label"] not in STORAGE:
                    continue
                near = {e["g"] for e in dets if e["g"] in reasons and e["label"] == d["label"]
                        and touches(d["box"], e["box"], cfg["touch_ratio"])}
                if near:
                    hits[d["g"]].add(fi)
                    groups.append(near | {d["g"]})
        added = False
        for g, fs in hits.items():
            if len(fs) >= cfg["min_frames"] and len(fs) >= cfg["min_fraction"] * len(seen[g]):
                reasons[g].append("touches_builtin")
                added = True
        if not added:
            break
    flagged = set(reasons)
    parent = {g: g for g in flagged}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for gs in groups:
        gs = sorted(gs & flagged)
        for g in gs[1:]:
            parent[find(g)] = find(gs[0])
    comps = defaultdict(list)
    for g in flagged:
        comps[find(g)].append(g)
    units, item_to_unit = [], {}
    order = sorted(comps.values(), key=lambda m: min(min(seen[g]) for g in m))
    for k, members in enumerate(order, 1):
        uid = f"B{k:03d}"
        members = sorted(members, key=lambda g: min(seen[g]))
        for g in members:
            item_to_unit[g] = uid
        units.append(
            {
                "unit_id": uid,
                "items": members,
                "reasons": {g: reasons[g] for g in members},
                "frames_in_row": {g: len(in_row[g]) for g in members},
                "frames_touching_kitchen": {g: len(in_ctx[g]) for g in members},
                "frames_seen": {g: len(seen[g]) for g in members},
            }
        )
    return {
        "item_to_unit": item_to_unit,
        "units": units,
        "reasons": dict(reasons),
        "rules": cfg,
    }


def track_map_from_items(rows: list[dict]) -> dict:
    """재등장 연결 items.csv 행들 → {track_id(int): 물품 ID}."""
    out = {}
    for r in rows:
        for t in str(r["track_ids"]).split(";"):
            if t:
                out[int(t)] = r["pred_item_id"]
    return out


__all__ = [
    "ATTACHABLE",
    "CONTEXT_TARGETS",
    "DEFAULTS",
    "STORAGE",
    "find_builtin_units",
    "frame_rows",
    "touches",
]
