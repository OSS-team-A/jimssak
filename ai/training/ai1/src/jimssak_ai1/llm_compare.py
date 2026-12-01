"""우리 모델 vs 상용 멀티모달 LLM API — 같은 공개 테스트 사진에서 '어떤 가구가 몇 개 있나' 비교.

비교 항목(둘 다 할 수 있는 일만): 품목별 있음/없음 Precision·Recall·F1, 개수 MAE·개수 정확도,
사진 1장당 지연시간, 사진 1장당 비용(LLM은 실제 응답 usage 토큰 × 설정 파일 단가).
LLM은 픽셀 마스크·영상 추적을 주지 않으므로 그 항목은 비교하지 않는다(우리 모델 고유 기능으로 따로
표기).

규칙
- 정답: LVIS/COCO 병합 테스트 라벨. LVIS 연합 규칙상 그 사진에서 확인되지 않은 품목은 채점에서 뺀다.
  개수는 '빠짐없이 라벨된' 품목(neg 또는 pos이면서 not_exhaustive 아님)만 채점한다.
- 사용 사진: COCO val2017 공개 사진만. 개인 방 영상·프레임은 절대 API로 보내지 않는다.
- API 호출은 키가 있을 때만. 키가 없으면 LLM 칸은 '미측정'으로 남긴다(추정값을 채우지 않는다).
- 비용은 응답의 usage 토큰으로 계산한다. 단가는 profile 설정값이며 출처·기준일을 함께 기록한다.
"""

from __future__ import annotations

import base64
import json
import os
import random
import time
from pathlib import Path

import numpy as np

from .common import imread, log, read_json, write_csv, write_json

KO = {
    "sofa": "소파",
    "bed": "침대",
    "mattress": "매트리스",
    "desk": "책상",
    "table": "식탁·테이블",
    "chair": "의자",
    "stool": "스툴",
    "ottoman": "오토만(발받침)",
    "cabinet": "수납장·캐비닛",
    "drawer_chest": "서랍장",
    "bookshelf": "책장",
    "television": "TV",
    "monitor": "모니터",
    "refrigerator": "냉장고",
    "dishwasher": "식기세척기",
    "microwave": "전자레인지",
    "air_conditioner": "에어컨",
    "mirror": "거울",
    "lamp": "스탠드·조명",
    "fan": "선풍기",
    "suitcase": "여행가방",
    "box": "상자",
    "bicycle": "자전거",
    "wardrobe": "옷장",
    "washing_machine": "세탁기",
    "oven": "오븐",
    "piano": "피아노",
}


def select_images(meta: dict, n: int, seed: int = 0) -> list[str]:
    """대상 품목이 하나 이상 있는 테스트 사진 중 n장 (고정 시드)."""
    names = sorted(k for k, v in meta.items() if v["pos"])
    random.Random(seed).shuffle(names)
    return sorted(names[:n])


def ground_truth(
    meta: dict, label_dir: Path, names: list[str], classes: list[str], imgs: list[str]
):
    """{이미지: {품목: {"present": bool|None, "count": int|None}}} — None은 채점 제외."""
    gt = {}
    for nm in imgs:
        m = meta[nm]
        cnt = {c: 0 for c in classes}
        lp = label_dir / (Path(nm).stem + ".txt")
        if lp.is_file():
            for ln in lp.read_text(encoding="utf-8").splitlines():
                if ln.split():
                    cnt[names[int(ln.split()[0])]] = cnt.get(names[int(ln.split()[0])], 0) + 1
        g = {}
        for c in classes:
            if c in m["neg"]:
                g[c] = {"present": False, "count": 0}
            elif c in m["pos"]:
                exh = c not in m["not_exhaustive"]
                g[c] = {"present": True, "count": cnt[c] if exh else None}
            else:
                g[c] = {"present": None, "count": None}
        gt[nm] = g
    return gt


def our_predictions(model_path: str, img_paths: list[Path], tax, classes, device, imgsz, conf=0.25):
    from ultralytics import YOLO

    model = YOLO(model_path)
    cls_map, _ = tax.model_class_to_code({int(k): v for k, v in model.names.items()})
    out, lat = {}, []
    for p in img_paths:
        img = imread(p)
        t0 = time.perf_counter()
        r = model.predict(img, conf=conf, imgsz=imgsz, device=device, verbose=False)[0]
        lat.append(time.perf_counter() - t0)
        cnt = {c: 0 for c in classes}
        for k in r.boxes.cls.tolist():
            c = cls_map.get(int(k))
            if c in cnt:
                cnt[c] += 1
        out[p.name] = cnt
    return out, lat


def score(gt: dict, pred: dict, classes: list[str]) -> dict:
    tp = fp = fn = 0
    abs_err, exact = [], []
    for nm, g in gt.items():
        if nm not in pred or pred[nm] is None:
            continue
        for c in classes:
            pv = int(pred[nm].get(c, 0) or 0)
            if g[c]["present"] is not None:
                if g[c]["present"] and pv > 0:
                    tp += 1
                elif g[c]["present"]:
                    fn += 1
                elif pv > 0:
                    fp += 1
            if g[c]["count"] is not None:
                abs_err.append(abs(pv - g[c]["count"]))
                exact.append(pv == g[c]["count"])
    P = tp / (tp + fp) if tp + fp else None
    R = tp / (tp + fn) if tp + fn else None
    return {
        "images_scored": sum(1 for nm in gt if pred.get(nm) is not None),
        "presence_TP": tp,
        "presence_FP": fp,
        "presence_FN": fn,
        "presence_precision": round(P, 4) if P is not None else None,
        "presence_recall": round(R, 4) if R is not None else None,
        "presence_f1": round(2 * P * R / (P + R), 4) if P and R else None,
        "count_pairs": len(abs_err),
        "count_MAE": round(float(np.mean(abs_err)), 4) if abs_err else None,
        "count_exact_rate": round(float(np.mean(exact)), 4) if exact else None,
    }


def _prompt(classes: list[str]) -> str:
    lines = "\n".join(f"- {c}: {KO.get(c, c)}" for c in classes)
    return (
        "You are evaluating a moving-service app. Count how many of each furniture/appliance "
        "category "
        "below are visible in the photo, including ones that are partly hidden or cut off at the "
        "edge. "
        "Count separate physical objects. Use 0 when a category is absent. Do not guess objects "
        "that are "
        "not visible.\nCategories (code: Korean name):\n" + lines
    )


def _schema(classes: list[str]) -> dict:
    return {
        "type": "object",
        "properties": {c: {"type": "integer"} for c in classes},
        "required": list(classes),
        "additionalProperties": False,
    }


def ask_llm(client, mcfg: dict, img_path: Path, classes: list[str]) -> dict:
    """사진 1장 → {"counts"|None, "usage", "latency_sec", "stop_reason", "served_model",
    "error"}."""
    import anthropic

    data = base64.standard_b64encode(img_path.read_bytes()).decode("utf-8")
    kw = {
        "model": mcfg["id"],
        "max_tokens": mcfg.get("max_tokens", 4000),
        "output_config": {
            "format": {"type": "json_schema", "schema": _schema(classes)},
            "effort": mcfg.get("effort", "medium"),
        },
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {"type": "base64", "media_type": "image/jpeg", "data": data},
                    },
                    {"type": "text", "text": _prompt(classes)},
                ],
            }
        ],
    }
    if mcfg.get("fallbacks"):
        kw["betas"] = ["server-side-fallback-2026-07-01"]
        kw["fallbacks"] = "default"
    t0 = time.perf_counter()
    rec = {"image": img_path.name, "model": mcfg["id"], "counts": None, "error": None}
    try:
        resp = client.beta.messages.create(**kw)
    except anthropic.APIStatusError as e:
        rec.update(error=f"HTTP {e.status_code}: {e.message}", latency_sec=time.perf_counter() - t0)
        return rec
    except anthropic.APIConnectionError as e:
        rec.update(error=f"연결 오류: {e}", latency_sec=time.perf_counter() - t0)
        return rec
    rec["latency_sec"] = round(time.perf_counter() - t0, 3)
    rec["stop_reason"] = resp.stop_reason
    rec["served_model"] = resp.model
    u = resp.usage
    rec["usage"] = {
        "input_tokens": u.input_tokens,
        "output_tokens": u.output_tokens,
        "cache_read_input_tokens": getattr(u, "cache_read_input_tokens", 0) or 0,
        "cache_creation_input_tokens": getattr(u, "cache_creation_input_tokens", 0) or 0,
    }
    if resp.stop_reason == "refusal":
        rec["error"] = "refusal"
        return rec
    text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
    try:
        js = json.loads(text)
        rec["counts"] = {c: max(0, int(js.get(c, 0))) for c in classes}
    except (ValueError, TypeError) as e:
        rec["error"] = f"JSON 해석 실패({resp.stop_reason}): {e}"
    return rec


def cost_usd(rec: dict, prices: dict) -> float | None:
    """usage 토큰 × 단가($/1M 토큰). 실제로 응답한 모델(served_model)의 단가를 쓴다."""
    u = rec.get("usage")
    p = prices.get(rec.get("served_model") or rec["model"]) or prices.get(rec["model"])
    if not u or not p:
        return None
    return (
        u["input_tokens"] * p["input"]
        + u["cache_creation_input_tokens"] * p.get("cache_write", p["input"])
        + u["cache_read_input_tokens"] * p.get("cache_read", p["input"])
        + u["output_tokens"] * p["output"]
    ) / 1e6


def run_llm_models(
    cfg: dict, img_dir: Path, imgs: list[str], classes: list[str], out_dir: Path
) -> dict:
    """설정된 LLM 모델들을 호출해 응답을 기록(jsonl, 이어하기 지원)하고 모델별 예측·비용을
    돌려준다."""
    import anthropic

    client = anthropic.Anthropic(max_retries=cfg.get("max_retries", 5))
    prices = {m["id"]: m["price_per_mtok"] for m in cfg["models"]}
    res = {}
    for m in cfg["models"]:
        fp = out_dir / f"llm_raw_{m['id']}.jsonl"
        done = {}
        if fp.is_file():
            for ln in fp.read_text(encoding="utf-8").splitlines():
                r = json.loads(ln)
                if r.get("counts") is not None:
                    done[r["image"]] = r
        with open(fp, "a", encoding="utf-8") as f:
            for k, nm in enumerate(imgs):
                if nm in done:
                    continue
                r = ask_llm(client, m, img_dir / nm, classes)
                r["cost_usd"] = cost_usd(r, prices)
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                f.flush()
                done[nm] = r
                if (k + 1) % 10 == 0:
                    log(f"    [{m['id']}] {k + 1}/{len(imgs)}")
        recs = [done[nm] for nm in imgs if nm in done]
        costs = [r["cost_usd"] for r in recs if r.get("cost_usd") is not None]
        lat = [r["latency_sec"] for r in recs if r.get("latency_sec")]
        res[m["id"]] = {
            "pred": {r["image"]: r["counts"] for r in recs},
            "errors": sum(1 for r in recs if r.get("error")),
            "refusals": sum(1 for r in recs if r.get("error") == "refusal"),
            "cost_usd_total": round(sum(costs), 4) if costs else None,
            "cost_usd_per_image": round(float(np.mean(costs)), 5) if costs else None,
            "latency_sec_mean": round(float(np.mean(lat)), 3) if lat else None,
            "effort": m.get("effort"),
            "price_per_mtok": m["price_per_mtok"],
        }
    return res


def comparison_table(gt, ours, ours_lat, llm, classes, our_label, our_cost_note) -> list[dict]:
    rows = [
        {
            "method": our_label,
            **score(gt, ours, classes),
            "latency_sec_mean": round(float(np.mean(ours_lat[1:] or ours_lat)), 4)
            if ours_lat
            else None,
            "cost_usd_per_image": None,
            "cost_note": our_cost_note,
            "errors": 0,
            "pixel_masks": "있음",
        }
    ]
    for mid, r in (llm or {}).items():
        rows.append(
            {
                "method": f"LLM {mid} (effort {r['effort']})",
                **score(gt, r["pred"], classes),
                "latency_sec_mean": r["latency_sec_mean"],
                "cost_usd_per_image": r["cost_usd_per_image"],
                "cost_note": f"usage 토큰 × 단가 {r['price_per_mtok']} $/1M (설정값)",
                "errors": r["errors"],
                "pixel_masks": "없음(개수만)",
            }
        )
    return rows


def run_stage(c) -> dict:
    """파이프라인 단계: 비교용 사진·정답·우리 모델 예측을 만들고, 키가 있으면 LLM까지 호출."""
    from .common import load_yaml

    cfg = c.p.get("llm_compare") or {}
    od = c.run / "eval" / "llm_compare"
    od.mkdir(parents=True, exist_ok=True)
    meta = read_json(c.ds / "lvis_seg" / "test_federated_meta.json")
    data = load_yaml(c.ds / "lvis_seg" / "data.yaml")
    names = [data["names"][i] for i in sorted(data["names"])]
    classes = list(names)
    imgs = select_images(meta, cfg.get("n_images", 100), cfg.get("seed", 0))
    img_dir = c.ds / "lvis_seg" / "images" / "test"
    gt = ground_truth(meta, c.ds / "lvis_seg" / "labels" / "test", names, classes, imgs)
    b1 = c.res("best_b1")
    ours, lat = our_predictions(
        b1["weights"],
        [img_dir / n for n in imgs],
        c.tax,
        classes,
        c.device,
        c.p["seg_models"][0]["imgsz"],
    )
    write_json(
        od / "compare_set.json",
        {
            "images": [
                {"name": n, "coco_url": meta[n]["coco_url"], "license": meta[n].get("license")}
                for n in imgs
            ],
            "classes": classes,
            "ground_truth": gt,
            "ours": {"label": b1["label"], "pred": ours, "latency_sec": lat, "device": c.device},
            "llm_config": cfg,
        },
    )
    llm, status = None, "미측정 — ANTHROPIC_API_KEY 없음. 사용자 PC에서 llm_compare.py로 실행 가능"
    if os.environ.get("ANTHROPIC_API_KEY") and cfg.get("models"):
        log(f"  LLM API 비교: 사진 {len(imgs)}장 × 모델 {len(cfg['models'])}개")
        llm = run_llm_models(cfg, img_dir, imgs, classes, od)
        status = "측정"
    rows = comparison_table(
        gt, ours, lat, llm, classes, f"ours {b1['label']}", f"자체 GPU({c.device}) — 호출 과금 없음"
    )
    write_csv(od / "llm_comparison.csv", rows, list(rows[0].keys()))
    out = {"status": status, "n_images": len(imgs), "rows": rows}
    write_json(od / "llm_comparison.json", out)
    c.set("llm_compare", out)
    return {"status": status, "ours_presence_f1": rows[0]["presence_f1"], "n_images": len(imgs)}
