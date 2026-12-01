#!/usr/bin/env python
"""라벨 초안 도구 (초안은 정답이 아님 — 사람이 labelme에서 모두 검수해야 학습에 씀).

1) 초안:  python data_tools/label_draft.py draft --video V.mp4 --out FR --session-id room02_s1 \
              --split train --room-id room02 --ours B1_m.pt --yoloe yoloe-26l-seg.pt \
              --text-pe yoloe_text_pe.pt --sam sam2.1_b.pt
          → FR/<split>/*.jpg + 같은 이름 .json(labelme), FR/_review/*.jpg(번호 그림),
            FR/frames_manifest.csv, FR/draft_meta.json
2) 검토 반영: python data_tools/label_draft.py apply --frames-root FR --review review.json \
              --sam sam2.1_b.pt --reviewer reviewer1
3) 사람 검수: labelme에서 사진을 모두 보고 고친 뒤 사진 표시 'reviewed'를 켜고 저장
4) 변환:  python data_tools/label_draft.py to-coco --frames-root FR --out FR/coco.json
[--extra-as-other]
          → python data_tools/cvat_coco_to_yolo.py --coco FR/coco.json --frames-root FR --out DS

영상·프레임은 이 컴퓨터에서만 처리한다(외부 전송 없음). 결과 폴더가 이미 있으면 거부한다.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jimssak_ai1.common import fail, log, write_json  # noqa: E402
from jimssak_ai1.label_draft import EXTRA, apply_review, labelme_to_coco, make_drafts  # noqa: E402
from jimssak_ai1.taxonomy import load_taxonomy  # noqa: E402


def write_labels_txt(root: Path, codes) -> Path:
    """labelme --labels 로 넘길 이름 목록(오타 방지). 품목 목록 + 아직 품목에 없는 새 이름."""
    p = root / "labels.txt"
    names = [c for c in codes if c != "other"] + list(EXTRA)
    p.write_text("\n".join(names) + "\n", encoding="utf-8")
    return p


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--taxonomy", type=Path, default=ROOT / "configs" / "taxonomy.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("draft")
    d.add_argument("--video", type=Path, required=True)
    d.add_argument("--out", type=Path, required=True)
    d.add_argument("--session-id", required=True)
    d.add_argument("--split", required=True, choices=["train", "val", "test"])
    d.add_argument("--room-id", required=True)
    d.add_argument("--ours", type=Path, required=True, help="우리 분할 모델 가중치")
    d.add_argument("--yoloe", type=Path, required=True)
    d.add_argument("--text-pe", type=Path, required=True)
    d.add_argument("--sam", type=Path, required=True, help="SAM 가중치(예: sam2.1_b.pt)")
    d.add_argument("--device", default="cpu")
    d.add_argument("--every-sec", type=float, default=1.0)
    d.add_argument("--max-frames", type=int, default=None)
    a = sub.add_parser("apply")
    a.add_argument("--frames-root", type=Path, required=True)
    a.add_argument("--review", type=Path, required=True)
    a.add_argument("--sam", type=Path, required=True)
    a.add_argument("--reviewer", required=True)
    a.add_argument("--device", default="cpu")
    a.add_argument("--force", action="store_true")
    c = sub.add_parser("to-coco")
    c.add_argument("--frames-root", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--extra-as-other", action="store_true")
    args = ap.parse_args(argv)
    codes = load_taxonomy(args.taxonomy).codes

    if args.cmd == "draft":
        if args.out.exists():
            fail(f"결과 폴더가 이미 있습니다(덮어쓰지 않음): {args.out}")
        meta = make_drafts(
            args.video,
            args.out,
            args.session_id,
            args.split,
            args.room_id,
            args.ours,
            args.yoloe,
            args.text_pe,
            args.sam,
            codes,
            device=args.device,
            cfg={"every_sec": args.every_sec},
            max_frames=args.max_frames,
        )
        write_labels_txt(args.out, codes)
        log(
            f"완료: 사진 {meta['frames']}장, "
            f"초안 물건 {meta['draft_objects']}개, {meta['seconds']}초"
        )
    elif args.cmd == "apply":
        review = json.loads(args.review.read_text(encoding="utf-8"))
        st = apply_review(
            args.frames_root,
            review,
            args.sam,
            codes,
            args.reviewer,
            device=args.device,
            force=args.force,
        )
        write_json(args.frames_root / f"apply_{args.reviewer}.json", st)
        log(f"반영: {st}")
    else:
        coco, rep = labelme_to_coco(args.frames_root, codes, args.extra_as_other)
        if not coco["images"]:
            fail("검수 완료(reviewed) 사진이 없어 만들 것이 없습니다")
        write_json(args.out, coco)
        log(
            f"완료: 검수 사진 {rep['reviewed']}장, 미검수 {len(rep['not_reviewed'])}장 제외, "
            f"물건 {len(coco['annotations'])}개 → {args.out}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
