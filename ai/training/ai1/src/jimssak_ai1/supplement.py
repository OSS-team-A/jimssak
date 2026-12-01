"""YOLOE 단어 프롬프트 보충 탐지: 우리 모델이 놓치거나 품목에 없는 물건을 보충한다.

역할 (실제 방 영상 시험 결과로 정함)
- 목록 보충(item): computer tower → pc_tower(컴퓨터 본체), desk → desk(책상), shelf →
shelf(선반·소형
  수납장). 시험에서 우리 모델이 여러 학습 설정에서 모두 놓친 책상·창가 수납장을 찾았다. computer
  tower는
  세로로 세운 모니터에 붙었고 실제 PC 본체는 못 찾았다(같은 자리를 우리 모델이 화면으로 잡으면
  버림).
- 붙박이 단서(context): sink·gas stove·countertop·kitchen cabinet. 목록에는 넣지 않고 builtin.py가
  '주방에 붙은 수납·가전'을 고르는 데만 쓴다.
- 나머지 단어(sofa, chair 등)는 시험 때와 같은 조건을 유지하려고 어휘에만 둔다. 결과는 버린다
  (우리 모델이 더 잘 잡거나 비슷했다).

규칙
- 우리 모델이 같은 자리에서 관련 품목으로 이미 잡은 것(박스 IoU≥dup_iou 또는 작은 박스가
  dup_contain 이상 포함, 보충 트랙 프레임의 dup_min_fraction 이상)은 버린다.
- 같은 자리를 서로 다른 단어로 잡은 보충 트랙끼리는 평균 확신도 높은 쪽만 남긴다.
- 확정/확인 필요 기준은 보충 탐지 프레임(stride마다 1장) 수로 센다. 값은 임시값이다.
- 재등장 연결(재식별)은 하지 않는다 → 같은 물건이 한참 뒤 다시 나오면 중복으로 남을 수 있다.
- AI 2 측정 입력(ai2_adapter)에는 넣지 않는다(품목 이름 규격을 AI 2와 아직 맞추지 않았다).

글자 인식 부품 없이 돌리기: 처음 한 번 text_pe 파일(단어 임베딩)을 만들어 두면 다음부터는
mobileclip·clip 패키지 없이 그 파일만으로 돈다(YOLOE.set_classes(names, embeddings)).
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from .common import fail, imwrite, log, write_json
from .relink import box_iou

VOCAB = [
    "desk",
    "shelf",
    "computer tower",
    "computer monitor",
    "kitchen cabinet",
    "countertop",
    "sink",
    "gas stove",
    "door",
    "air conditioner",
    "sofa",
    "chair",
    "bar stool",
    "floor lamp",
    "microwave",
    "mattress",
    "television",
    "refrigerator",
    "intercom",
]
ITEM = {
    "computer tower": ("pc_tower", "컴퓨터 본체"),
    "desk": ("desk", "책상"),
    "shelf": ("shelf", "선반·소형 수납장"),
}
CONTEXT = {"sink", "gas stove", "countertop", "kitchen cabinet"}
RELATED = {  # 우리 모델이 이 품목으로 같은 자리를 잡았으면 보충하지 않음
    "desk": {"desk", "table"},
    "shelf": {"cabinet", "bookshelf", "drawer_chest", "wardrobe"},
    # 2026-11-29: YOLOE가 세로로 세운 모니터를 computer tower로 부름 → 우리 모델이 같은 자리를
    #   화면으로
    # 잡았으면 버린다
    "pc_tower": {"television", "monitor"},
}
DEFAULTS = {
    "stride": 6,
    "conf": 0.1,
    "iou": 0.7,
    "imgsz": 640,
    "confirm_min_frames": 4,
    "confirm_min_mean_conf": 0.35,
    "review_min_frames": 2,
    "review_min_mean_conf": 0.2,
    "dup_iou": 0.5,
    "dup_contain": 0.8,
    "dup_min_fraction": 0.5,
}


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_model(
    weights: Path, text_pe: Path | None = None, vocab: list[str] | None = None
):
    """YOLOE 모델 + 어휘(기본 VOCAB). text_pe 파일이 있으면 그것을 쓰고, 없으면 만들어 저장한다."""
    vocab = list(vocab or VOCAB)
    import torch
    from ultralytics import YOLOE

    weights = Path(weights)
    if not weights.is_file():
        fail(f"YOLOE 가중치가 없습니다: {weights}")
    model = YOLOE(str(weights))
    pe = None
    if text_pe and Path(text_pe).is_file():
        obj = torch.load(text_pe, map_location="cpu", weights_only=True)
        if list(obj.get("vocab", [])) != vocab or obj.get("weights_sha256") != _sha256(
            weights
        ):
            fail(f"단어 임베딩 파일이 지금 어휘·가중치와 맞지 않습니다: {text_pe}")
        pe = obj["pe"]
    if pe is None:
        log("YOLOE 단어 임베딩 계산(글자 인식 부품 필요, 처음이면 내려받음)")
        pe = model.get_text_pe(vocab)
        if text_pe:
            torch.save(
                {"vocab": vocab, "pe": pe.cpu(), "weights_sha256": _sha256(weights)},
                text_pe,
            )
    model.set_classes(vocab, pe)
    return model


def _crop(frame, box, pad=0.05):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    px, py = (x2 - x1) * pad, (y2 - y1) * pad
    x1, y1 = int(max(0, x1 - px)), int(max(0, y1 - py))
    x2, y2 = int(min(w, x2 + px)), int(min(h, y2 + py))
    return frame[y1:y2, x1:x2]


def run_supplement(
    video: Path,
    weights: Path,
    out_dir: Path,
    device: str = "cpu",
    text_pe: Path | None = None,
    cfg: dict | None = None,
    max_frames: int | None = None,
) -> dict:
    """영상 → out_dir/supp_frames.jsonl + 보충 후보 대표 사진(items/yoloe_T*/) + supp_run.json."""
    import cv2
    from ultralytics.trackers.track import TRACKER_MAP
    from ultralytics.utils import YAML, IterableSimpleNamespace

    from .video_io import cleanup_temp, open_video

    cfg = {**DEFAULTS, **(cfg or {})}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    model = load_model(weights, text_pe)
    import ultralytics.cfg as ucfg

    tcfg = IterableSimpleNamespace(
        **YAML.load(str(Path(ucfg.__file__).parent / "trackers" / "botsort.yaml"))
    )
    tcfg.device = device
    tracker = TRACKER_MAP[tcfg.tracker_type](args=tcfg)
    cap, vinfo, tmp = open_video(video)
    fps = vinfo.fps or 30.0
    best = {}  # track_id → (conf, frame_idx)
    t0 = time.perf_counter()
    n_read = n_proc = 0
    with open(out_dir / "supp_frames.jsonl", "w", encoding="utf-8") as jf:
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                fidx = n_read
                n_read += 1
                if fidx % cfg["stride"]:
                    continue
                if max_frames is not None and n_proc >= max_frames:
                    break
                n_proc += 1
                r = model.predict(
                    frame,
                    conf=cfg["conf"],
                    iou=cfg["iou"],
                    imgsz=cfg["imgsz"],
                    device=device,
                    verbose=False,
                )[0]
                trk = tracker.update(r.boxes.cpu().numpy(), frame)
                tid_of = {int(row[-1]): int(row[4]) for row in trk} if len(trk) else {}
                dets = []
                polys = r.masks.xy if r.masks is not None else []
                for i, (b, c, k) in enumerate(
                    zip(
                        r.boxes.xyxy.tolist(),
                        r.boxes.conf.tolist(),
                        r.boxes.cls.tolist(),
                    )
                ):
                    name = VOCAB[int(k)]
                    role = (
                        "item"
                        if name in ITEM
                        else "context"
                        if name in CONTEXT
                        else None
                    )
                    if role is None:
                        continue
                    d = {
                        "name": name,
                        "role": role,
                        "conf": round(float(c), 4),
                        "box_xyxy": [round(float(v), 1) for v in b],
                        "track_id": tid_of.get(i),
                    }
                    if role == "item" and i < len(polys) and len(polys[i]) >= 3:
                        ap = cv2.approxPolyDP(
                            np.asarray(polys[i], np.float32), 1.5, True
                        )
                        d["mask_polygon"] = ap.reshape(-1, 2).round(1).tolist()
                    dets.append(d)
                    t = d["track_id"]
                    if (
                        role == "item"
                        and t is not None
                        and d["conf"] > best.get(t, (0,))[0]
                    ):
                        best[t] = (d["conf"], fidx)
                        dd = out_dir / "items" / f"yoloe_T{t:05d}"
                        imwrite(dd / "rep1_crop.jpg", _crop(frame, b))
                        small = cv2.resize(frame, None, fx=0.5, fy=0.5)
                        x1, y1, x2, y2 = (int(v * 0.5) for v in b)
                        cv2.rectangle(small, (x1, y1), (x2, y2), (0, 0, 255), 3)
                        imwrite(dd / "rep1_frame.jpg", small)
                jf.write(
                    json.dumps(
                        {
                            "frame_idx": fidx,
                            "time_sec": round(fidx / fps, 3),
                            "detections": dets,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        finally:
            cap.release()
            cleanup_temp(tmp)
    sec = time.perf_counter() - t0
    meta = {
        "schema": "jimssak.ai1_supplement.v1",
        "video": str(video),
        "fps": fps,
        "frames_read": n_read,
        "frames_processed": n_proc,
        "weights": Path(weights).name,
        "weights_sha256": _sha256(Path(weights)),
        "vocab": VOCAB,
        "item_words": {k: v[0] for k, v in ITEM.items()},
        "context_words": sorted(CONTEXT),
        "device": device,
        "seconds": round(sec, 2),
        "sec_per_frame": round(sec / max(1, n_proc), 3),
        "cfg": cfg,
    }
    write_json(out_dir / "supp_run.json", meta)
    return meta


def _contain(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return inter / small if small > 0 else 0.0


def _same_spot(a, b, cfg) -> bool:
    return box_iou(a, b) >= cfg["dup_iou"] or _contain(a, b) >= cfg["dup_contain"]


def build_supplement(
    supp_dir: Path, our_frames_jsonl: Path | None, cfg: dict | None = None
) -> dict:
    """보충 탐지 결과 → 목록 보충 후보 + 붙박이 판정용 프레임.

    반환 {"items": [...], "dropped": [...], "frames": {frame_idx: {"items": [...], "context":
    [...]}}}
    """
    cfg = {**DEFAULTS, **(cfg or {})}
    supp_dir = Path(supp_dir)
    rows = [
        json.loads(x)
        for x in (supp_dir / "supp_frames.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if x.strip()
    ]
    ours = defaultdict(list)
    if our_frames_jsonl and Path(our_frames_jsonl).is_file():
        want = {r["frame_idx"] for r in rows}
        with open(our_frames_jsonl, encoding="utf-8") as f:
            for line in f:
                fr = json.loads(line)
                if fr["frame_idx"] in want:
                    ours[fr["frame_idx"]] = [
                        (d["category"], d["box_xyxy"]) for d in fr["detections"]
                    ]
    tracks = defaultdict(list)
    for r in rows:
        for d in r["detections"]:
            if d["role"] == "item" and d.get("track_id") is not None:
                tracks[d["track_id"]].append(
                    {**d, "frame_idx": r["frame_idx"], "t": r["time_sec"]}
                )

    kept, dropped = {}, []
    for tid, ds in tracks.items():
        # 한 트랙 안에서 단어가 바뀌면 가장 많이 나온 단어
        names = defaultdict(int)
        for d in ds:
            names[d["name"]] += 1
        word = max(names, key=names.get)
        code, ko = ITEM[word]
        n, mc = len(ds), float(np.mean([d["conf"] for d in ds]))
        if n >= cfg["confirm_min_frames"] and mc >= cfg["confirm_min_mean_conf"]:
            status = "confirmed"
        elif n >= cfg["review_min_frames"] and mc >= cfg["review_min_mean_conf"]:
            status = "needs_review"
        else:
            dropped.append(
                {"track": tid, "word": word, "why": "짧거나 확신도 낮음", "n": n}
            )
            continue
        dup = sum(
            any(
                c in RELATED[code] and _same_spot(d["box_xyxy"], b, cfg)
                for c, b in ours[d["frame_idx"]]
            )
            for d in ds
        )
        if RELATED[code] and dup >= cfg["dup_min_fraction"] * n:
            dropped.append(
                {"track": tid, "word": word, "why": "우리 모델이 이미 잡음", "n": n}
            )
            continue
        kept[tid] = {
            "word": word,
            "code": code,
            "ko": ko,
            "status": status,
            "dets": ds,
            "mean": mc,
        }
    # 같은 자리를 다른 단어로 잡은 보충 트랙끼리
    ids = sorted(kept, key=lambda t: -kept[t]["mean"])
    for i, a in enumerate(ids):
        if a not in kept:
            continue
        fa = {d["frame_idx"]: d["box_xyxy"] for d in kept[a]["dets"]}
        for b in ids[i + 1 :]:
            if b not in kept:
                continue
            fb = {d["frame_idx"]: d["box_xyxy"] for d in kept[b]["dets"]}
            common = set(fa) & set(fb)
            same = sum(_same_spot(fa[f], fb[f], cfg) for f in common)
            if common and same >= cfg["dup_min_fraction"] * min(len(fa), len(fb)):
                dropped.append(
                    {
                        "track": b,
                        "word": kept[b]["word"],
                        "why": f"보충 트랙 {a}와 같은 자리",
                        "n": len(fb),
                    }
                )
                del kept[b]
    items = []
    order = sorted(kept, key=lambda t: kept[t]["dets"][0]["t"])
    tid2sid = {}
    for k, tid in enumerate(order, 1):
        v = kept[tid]
        sid = f"S{k:05d}"
        tid2sid[tid] = sid
        bestd = max(v["dets"], key=lambda d: d["conf"])
        items.append(
            {
                "source_item_id": sid,
                "supp_track_id": tid,
                "class_name": v["code"],
                "class_name_ko": v["ko"],
                "model_class": f"yoloe:{v['word']}",
                "status": v["status"],
                "confidence": round(v["mean"], 4),
                "n_frames_sampled": len(v["dets"]),
                "first_seen_timestamp": v["dets"][0]["t"],
                "last_seen_timestamp": v["dets"][-1]["t"],
                "best_frame_idx": bestd["frame_idx"],
                "box_xyxy": bestd["box_xyxy"],
                "mask_polygon": bestd.get("mask_polygon"),
                "rep_dir": f"items/yoloe_T{tid:05d}",
            }
        )
    frames = {}
    for r in rows:
        its = [
            {
                "g": tid2sid[d["track_id"]],
                "label": kept[d["track_id"]]["code"],
                "conf": d["conf"],
                "box": d["box_xyxy"],
            }
            for d in r["detections"]
            if d["role"] == "item" and d.get("track_id") in tid2sid
        ]
        ctx = [
            {"label": d["name"], "conf": d["conf"], "box": d["box_xyxy"]}
            for d in r["detections"]
            if d["role"] == "context"
        ]
        frames[r["frame_idx"]] = {"items": its, "context": ctx}
    return {"items": items, "dropped": dropped, "frames": frames, "rules": cfg}


__all__ = [
    "CONTEXT",
    "DEFAULTS",
    "ITEM",
    "VOCAB",
    "build_supplement",
    "load_model",
    "run_supplement",
]
