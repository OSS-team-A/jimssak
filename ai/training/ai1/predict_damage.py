"""Run the wood-damage detector on item photos and write what it found as JSON.

The after-move comparison (``ai/service/damage.py``) cuts item photos out of the before- and
after-move videos and runs this script as a subprocess, so Ultralytics is only needed in
AI 1's environment. Settings default to the ones of the public test: input size 1024 (the
training size) and confidence 0.25 (the operating point in ``detection/evaluate.py``).

    python predict_damage.py --weights B4_wood_damage_det_best.pt --images crops/ --out found.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--weights", required=True, type=Path, help="wood-damage weights (.pt)")
    parser.add_argument("--images", required=True, type=Path, help="folder of item photos")
    parser.add_argument("--out", required=True, type=Path, help="JSON file to write")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    if not args.weights.is_file():
        parser.error(f"weights not found: {args.weights}")
    images = sorted(p for p in args.images.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)

    from ultralytics import YOLO

    model = YOLO(str(args.weights))
    found: dict[str, list[dict]] = {}
    for path in images:
        result = model.predict(str(path), conf=args.conf, imgsz=args.imgsz, device=args.device,
                               verbose=False)[0]
        names = result.names
        found[path.name] = [
            {"kind": names[int(c)], "confidence": round(float(s), 4),
             "box": [round(float(v), 1) for v in b]}
            for c, s, b in zip(result.boxes.cls.tolist(), result.boxes.conf.tolist(),
                               result.boxes.xyxy.tolist(), strict=True)
        ]
    args.out.write_text(json.dumps({"weights": args.weights.name, "conf": args.conf,
                                    "imgsz": args.imgsz, "images": found}, ensure_ascii=False),
                        encoding="utf-8")
    print(f"{len(images)} photos, {sum(bool(v) for v in found.values())} with damage")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
