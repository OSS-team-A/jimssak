"""YOLOE 보충 탐지만 따로 돌린다(우리 모델 영상 실행과 같은 영상 파일이어야 프레임 번호가 맞는다).

    python yoloe_supplement.py --video V.mp4 --weights yoloe-26l-seg.pt --output SUPP \\
        --text-pe yoloe_text_pe.pt --device cpu

- 결과 SUPP 폴더를 relist_video.py --supplement SUPP 로 넘기면 목록에 보충 후보가 붙는다.
- --text-pe 파일이 없으면 처음 한 번 단어 임베딩을 계산해 저장한다. 이때만 글자 인식 부품
  (mobileclip2_b.ts, 약 242MB)과 clip 패키지(git+https://github.com/ultralytics/CLIP.git)가
  필요하다. 파일이 생긴 뒤에는 필요 없다.
- 영상은 이 컴퓨터에서만 처리한다(외부 전송 없음). 결과 폴더가 이미 있으면 거부한다.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from jimssak_ai1.supplement import DEFAULTS, run_supplement  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument(
        "--weights",
        type=Path,
        required=True,
        help="yoloe-26l-seg.pt 등 YOLOE 분할 가중치",
    )
    ap.add_argument("--output", type=Path, required=True, help="새 결과 폴더")
    ap.add_argument(
        "--text-pe", type=Path, default=None, help="단어 임베딩 캐시 파일(.pt)"
    )
    ap.add_argument("--device", default="cpu", help="cpu 또는 cuda:0 (자동 전환 없음)")
    ap.add_argument(
        "--stride", type=int, default=DEFAULTS["stride"], help="몇 프레임마다 볼지"
    )
    ap.add_argument(
        "--max-frames", type=int, default=None, help="(시험용) 처리할 최대 프레임 수"
    )
    a = ap.parse_args(argv)
    if not a.video.is_file():
        print(f"영상이 없습니다: {a.video}", file=sys.stderr)
        return 2
    if a.output.exists():
        print(f"결과 폴더가 이미 있습니다(덮어쓰지 않음): {a.output}", file=sys.stderr)
        return 2
    meta = run_supplement(
        a.video,
        a.weights,
        a.output,
        device=a.device,
        text_pe=a.text_pe,
        cfg={"stride": a.stride},
        max_frames=a.max_frames,
    )
    print(
        f"완료: {meta['frames_processed']}장, {meta['seconds']}초 "
        f"({meta['sec_per_frame']}초/장) → {a.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
