"""YOLOE 단어 프롬프트 시험: 학습 없이 단어만 주고 같은 영상에서 무엇을 찾는지 본다.

    python yoloe_probe.py --video V.mp4 --weights yoloe-26l-seg.pt --output OUT [--stride 6]

- 가중치(yoloe-26l-seg.pt)와 글자 인식 부품(mobileclip2_b.ts)은 현재 폴더에 없으면 Ultralytics
  공식 배포처에서 자동으로 받는다(약 75MB + 242MB). 받은 파일이 있는 폴더에서 실행하면 다시 받지
  않는다. 'clip' 패키지가 필요하다: python -m pip install git+https://github.com/ultralytics/CLIP.git
- OUT은 새 폴더여야 한다. 영상은 이 컴퓨터에서만 처리한다(외부 전송 없음).
- 결과는 정답이 아니다. 장면 사진을 사람이 보고 판정해야 한다.
"""

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
from ultralytics import YOLOE

NAMES = [
    # 우리가 놓치는 것
    "desk",
    "shelf",
    "computer tower",
    "computer monitor",
    # 붙박이·설비 단서
    "kitchen cabinet",
    "countertop",
    "sink",
    "gas stove",
    "door",
    "air conditioner",
    # 이미 잡는 것(비교용)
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
KEY_SEC = [0.5, 4.5, 8.5, 12.0, 14.0, 20.5]

ap = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawTextHelpFormatter
)
ap.add_argument("--video", type=Path, required=True)
ap.add_argument("--weights", type=Path, default=Path("yoloe-26l-seg.pt"))
ap.add_argument("--output", type=Path, required=True)
ap.add_argument("--stride", type=int, default=6, help="몇 프레임마다 볼지(기본 6)")
a = ap.parse_args()
if not a.video.is_file():
    sys.exit(f"영상이 없습니다: {a.video}")
video, weights, out, stride = a.video, a.weights, a.output, a.stride
out.mkdir(parents=True, exist_ok=False)

model = YOLOE(str(weights))
model.set_classes(NAMES, model.get_text_pe(NAMES))

cap = cv2.VideoCapture(str(video))
fps = cap.get(cv2.CAP_PROP_FPS)
n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
key_frames = {round(s * fps): s for s in KEY_SEC}
rows, per_cls = [], defaultdict(list)
t0 = time.perf_counter()
fi, done = -1, 0
while True:
    ok, im = cap.read()
    if not ok:
        break
    fi += 1
    if fi % stride and fi not in key_frames:
        continue
    r = model.predict(
        im, conf=0.1, iou=0.7, imgsz=640, verbose=False, retina_masks=False
    )[0]
    dets = []
    for b, c, k in zip(
        r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist()
    ):
        name = NAMES[int(k)]
        dets.append(
            {"name": name, "conf": round(c, 3), "box": [round(v, 1) for v in b]}
        )
        per_cls[name].append((fi / fps, c))
    rows.append({"frame_idx": fi, "time_sec": round(fi / fps, 3), "detections": dets})
    done += 1
    if fi in key_frames:
        vis = r.plot(conf=True, line_width=3, font_size=22)
        vis = cv2.resize(vis, (540, 960))
        cv2.putText(
            vis,
            f"YOLOE {key_frames[fi]:.1f}s",
            (10, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 0, 255),
            3,
        )
        cv2.imencode(".jpg", vis)[1].tofile(
            str(out / f"yoloe_{key_frames[fi]:04.1f}s.jpg")
        )
elapsed = time.perf_counter() - t0

summary = []
for name in NAMES:
    xs = per_cls.get(name, [])
    strong = [t for t, c in xs if c >= 0.35]
    summary.append(
        {
            "name": name,
            "frames_any": len({round(t, 3) for t, _ in xs}),
            "frames_conf_ge_0.35": len({round(t, 3) for t in strong}),
            "max_conf": round(max((c for _, c in xs), default=0.0), 3),
            "time_range_conf_ge_0.35": [round(min(strong), 2), round(max(strong), 2)]
            if strong
            else None,
        }
    )
with open(out / "frames.jsonl", "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
meta = {
    "video": video.name,
    "fps": fps,
    "frames_total": n,
    "frames_run": done,
    "stride": stride,
    "weights": weights.name,
    "prompts": NAMES,
    "seconds": round(elapsed, 1),
    "sec_per_frame": round(elapsed / max(done, 1), 3),
    "device": "cpu",
    "per_class": summary,
}
(out / "summary.json").write_text(
    json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8"
)
for s in summary:
    print(s)
print(f"frames {done}, {elapsed:.1f}s, {elapsed / max(done, 1):.2f}s/frame")
