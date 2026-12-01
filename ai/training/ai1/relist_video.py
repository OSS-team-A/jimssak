"""탐지를 다시 돌리지 않고, 끝난 영상 결과 폴더로 물품 목록만 다시 만든다.

규칙(재등장 연결 임계값, 붙박이 묶음, TV·모니터 이름)을 바꾼 뒤 같은 영상에서 무엇이 달라지는지
확인할 때 쓴다. 입력 폴더는 읽기만 하고, 결과는 새 폴더에 쓴다(이미 있으면 거부).

필요한 입력 파일(영상 실행 결과 폴더): frames.jsonl, items.csv, track_features.npz,
track_embeddings.npz(학습된 재식별 임베딩), run_manifest.json

예)
    python relist_video.py --run results/ --video-id real_video --output relist_out
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from jimssak_ai1.ai2_adapter import build_measurement_input, write_job  # noqa: E402
from jimssak_ai1.builtin import find_builtin_units, track_map_from_items  # noqa: E402
from jimssak_ai1.common import read_csv, write_csv, write_json  # noqa: E402
from jimssak_ai1.pipeline import ITEM_FIELDS  # noqa: E402
from jimssak_ai1.supplement import build_supplement  # noqa: E402
from jimssak_ai1.video_items import (  # noqa: E402
    RELINK_CLASS,
    build_item_json,
    effective_relink_threshold,
    embedding_relink,
)


def pair_table(run: Path, E: dict, groups: list[dict]) -> list[dict]:
    """같은 품목·시간 안 겹침 트랙 쌍의 유사도와 실제 병합 여부(임계값 검토용)."""
    items = {r["pred_item_id"]: r for r in read_csv(run / "items.csv")}
    feats = np.load(run / "track_features.npz")
    g_of = {}
    for g in groups:
        for t in g["track_ids"].split(";"):
            if t:
                g_of[f"T{int(t):05d}"] = g["pred_item_id"]
    ids = sorted(k for k in items if k in E)
    out = []
    for i, a in enumerate(ids):
        for b in ids[i + 1 :]:
            ca = RELINK_CLASS.get(items[a]["category"], items[a]["category"])
            cb = RELINK_CLASS.get(items[b]["category"], items[b]["category"])
            if ca != cb:
                continue
            overlap = bool(
                np.intersect1d(feats[f"{a}__frames"], feats[f"{b}__frames"]).size
            )
            out.append(
                {
                    "track_a": a,
                    "track_b": b,
                    "category": ca,
                    "similarity": round(float(E[a] @ E[b]), 4),
                    "same_frame": overlap,
                    "same_group": g_of.get(a) == g_of.get(b),
                    "a_time": f"{items[a]['first_time_sec']}-{items[a]['last_time_sec']}",
                    "b_time": f"{items[b]['first_time_sec']}-{items[b]['last_time_sec']}",
                }
            )
    return sorted(out, key=lambda r: -r["similarity"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    ap.add_argument("--run", type=Path, required=True, help="끝난 영상 결과 폴더")
    ap.add_argument(
        "--output", type=Path, required=True, help="새 결과 폴더(이미 있으면 거부)"
    )
    ap.add_argument("--video-id", default="video")
    ap.add_argument(
        "--selected-threshold",
        type=float,
        default=None,
        help="학습 단계가 고른 재등장 연결 임계값(예: 0.3). 하한보다 낮으면 하한이 쓰인다",
    )
    ap.add_argument(
        "--min-threshold",
        type=float,
        default=None,
        help="임계값 하한(기본 0.85, 임시값)",
    )
    ap.add_argument(
        "--no-builtin", action="store_true", help="붙박이 묶음 제외를 끈다(비교용)"
    )
    ap.add_argument(
        "--supplement",
        type=Path,
        default=None,
        help="yoloe_supplement.py 결과 폴더(같은 영상 파일). 주면 보충 후보·주방 단서를 쓴다",
    )
    ap.add_argument(
        "--no-relink",
        action="store_true",
        help="재등장 연결을 하지 않는다(재식별 임베딩이 없을 때. 트랙 하나 = 물품 하나)",
    )
    a = ap.parse_args(argv)

    run = a.run.resolve()
    need = ["frames.jsonl", "items.csv", "track_features.npz"]
    if not a.no_relink:
        need.append("track_embeddings.npz")
    miss = [n for n in need + ["run_manifest.json"] if not (run / n).is_file()]
    if miss:
        print(
            f"입력 폴더에 필요한 파일이 없습니다: {', '.join(miss)} ({run})",
            file=sys.stderr,
        )
        return 2
    out = a.output.resolve()
    if out.exists():
        print(f"결과 폴더가 이미 있습니다(덮어쓰지 않음): {out}", file=sys.stderr)
        return 2
    out.mkdir(parents=True)

    supp = None
    if a.supplement:
        if not (a.supplement / "supp_frames.jsonl").is_file():
            print(f"보충 결과가 없습니다: {a.supplement}", file=sys.stderr)
            return 2
        supp = build_supplement(a.supplement, run / "frames.jsonl")
        write_json(
            out / "supplement_decisions.json",
            {
                "items": supp["items"],
                "dropped": supp["dropped"],
                "rules": supp["rules"],
            },
        )
    if a.no_relink:
        thr, E = None, {}
        groups = read_csv(run / "items.csv")
        write_csv(out / "relink_trained" / "items.csv", groups, ITEM_FIELDS)
    else:
        thr = effective_relink_threshold(a.selected_threshold, a.min_threshold)
        Z = np.load(run / "track_embeddings.npz")
        E = {k: Z[k] for k in Z.files}
        groups = embedding_relink(run, E, thr, out / "relink_trained", "trained")
    builtin = (
        None
        if a.no_builtin
        else find_builtin_units(
            run / "frames.jsonl",
            track_map_from_items(groups),
            supplement_frames=supp["frames"] if supp else None,
        )
    )
    doc = build_item_json(
        run_dir=run,
        items_csv=out / "relink_trained" / "items.csv",
        video_id=a.video_id,
        model_label=f"relist (임계 {thr})" if thr else "relist (재등장 연결 없음)",
        emb_ref=None,
        emb_keys=None,
        out_path=out / "items_final.json",
        builtin=builtin,
        supplement=supp,
        supplement_rel=str(a.supplement.resolve()) if a.supplement else "supplement",
    )
    ai2 = write_job(
        out / "ai2_input",
        build_measurement_input(
            run,
            out / "relink_trained" / "items.csv",
            a.video_id,
            embeddings_npz=run / "track_embeddings.npz",
            relink_threshold=thr,
        ),
    )
    pairs = pair_table(run, E, groups) if E else []
    if pairs:
        write_csv(out / "relink_pairs.csv", pairs, list(pairs[0].keys()))
    summary = {
        "source_run": str(run),
        "relink_threshold": thr,
        "n_items": doc["n_items"],
        "n_auto_confirmed": doc["n_auto_confirmed"],
        "n_supplement_items": doc["n_supplement_items"],
        "n_excluded_builtin": doc["n_excluded_builtin"],
        "builtin_units": doc["builtin_units"],
        "builtin_reasons": (builtin or {}).get("reasons", {}),
        "ai2_input": ai2,
        "accuracy": "미측정 — 정답 목록과 사람이 맞춰 봐야 함",
    }
    write_json(out / "summary.json", summary)
    print(
        f"완료: 목록 {doc['n_items']}개(자동 확정 {doc['n_auto_confirmed']}), "
        f"보충 {doc['n_supplement_items']}개 포함, "
        f"붙박이로 뺀 것 {doc['n_excluded_builtin']}개, 임계값 {thr} → {out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
