"""짐싹 AI 분석기 점검(selftest.bat이 부른다). 백엔드 작업은 가져가지 않는다.

1. 장치: PyTorch·CUDA·GPU 이름, GPU에서 실제 계산이 되는지
2. 파일: MANIFEST.json의 SHA-256과 묶음 파일 비교
3. 모델 불러오기: AI 2 깊이 모델, AI 1 세그멘테이션(빈 사진 1장 추론), 재식별(DINOv2) — 각 걸린 시간
4. 서버·키: 작업을 가져가지 않는 요청 1번으로 키가 맞는지 확인(404면 정상)
5. (--video를 주면) 영상 1편을 인식→측정까지 끝까지 돌려 걸린 시간과 결과를 남긴다(서버로 보내지
않음)

결과는 화면과 logs/selftest-<시각>.json에 남는다. 문제가 생기면 그 파일을 보내 주면 된다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_env as ce  # noqa: E402

LIMIT_SEC = 600  # 백엔드 analysis_timeout_seconds 기본값(작업 생성부터 결과까지)
USER_EDITABLE = {"worker.env.example", "README_KO.txt"}  # 실행에 쓰지 않는 안내·예시 파일


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="짐싹 AI 분석기 점검")
    ap.add_argument("--video", type=Path, help="끝까지 돌려 볼 영상(mp4/mov). 서버로 보내지 않음")
    ap.add_argument("--skip-server", action="store_true", help="서버·키 확인을 건너뜀")
    ap.add_argument("--skip-hash", action="store_true", help="파일 SHA-256 확인을 건너뜀")
    a = ap.parse_args(argv)
    rep = {"time": datetime.now().isoformat(timespec="seconds"), "checks": {}, "ok": True}
    ce.LOGS.mkdir(exist_ok=True)
    out = ce.LOGS / f"selftest-{datetime.now():%Y%m%d-%H%M%S}.json"

    def step(name, fn):
        print(f"\n[{name}]", flush=True)
        t = time.time()
        try:
            res = fn()
            rep["checks"][name] = {"ok": True, "sec": round(time.time() - t, 2), **(res or {})}
            print(f"  -> 통과 ({time.time() - t:.1f}초)", flush=True)
            return True
        except Exception as e:  # 점검은 끝까지 진행하고 모두 기록
            rep["ok"] = False
            rep["checks"][name] = {
                "ok": False,
                "sec": round(time.time() - t, 2),
                "error": f"{type(e).__name__}: {e}",
                "trace": traceback.format_exc()[-3000:],
            }
            print(f"  -> 실패: {type(e).__name__}: {e}", flush=True)
            return False

    try:
        cfg = ce.read_config()
    except ce.ConfigError as e:
        print(f"[오류] {e}")
        return 2
    ce.apply_env_here(cfg)
    dev = cfg["DEVICE"]
    rep["config"] = {
        k: (v if k != "ANALYSIS_WORKER_KEY" else ("(있음)" if v else "(비어 있음)"))
        for k, v in cfg.items()
    }
    rep["system"] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "root": str(ce.ROOT),
    }

    def check_device():
        import torch

        info = {
            "torch": torch.__version__,
            "cuda_build": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
        }
        print(
            f"  PyTorch {info['torch']} (CUDA 빌드 {info['cuda_build']}) "
            f"| GPU 사용 가능: {info['cuda_available']}"
        )
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            info.update(
                gpu=p.name,
                vram_gb=round(p.total_memory / 2**30, 1),
                capability=f"{p.major}.{p.minor}",
            )
            print(f"  GPU: {p.name}, 메모리 {info['vram_gb']}GB, 연산 능력 {info['capability']}")
            x = torch.randn(2048, 2048, device="cuda")
            y = (x @ x).sum().item()  # 실제 GPU 계산
            torch.cuda.synchronize()
            info["matmul_ok"] = bool(y == y)
        if dev == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "DEVICE=cuda인데 GPU를 쓸 수 없습니다(드라이버 또는 CUDA용 PyTorch 설치 확인). "
                "CPU로 바꾸지 않습니다."
            )
        return info

    def check_files():
        miss = ce.missing_files()
        if miss:
            raise FileNotFoundError("빠진 파일: " + ", ".join(miss))
        man = json.loads((ce.ROOT / "MANIFEST.json").read_text(encoding="utf-8"))
        bad, edited = [], []
        if not a.skip_hash:
            for rel, meta in man["files"].items():
                p = ce.ROOT / rel
                if not p.is_file() or sha256(p) != meta["sha256"]:
                    # 안내서·설정 예시는 사람이 열어 고칠 수 있는 파일이라 실패로 보지 않는다
                    (edited if rel in USER_EDITABLE else bad).append(rel)
        if edited:
            print(
                "  (참고) 사람이 고칠 수 있는 파일이 묶음과 다름 — 실행에는 영향 없음: "
                + ", ".join(edited)
            )
        if bad:
            raise ValueError("SHA-256이 다르거나 없는 파일: " + ", ".join(bad[:10]))
        return {
            "files_checked": 0 if a.skip_hash else len(man["files"]),
            "package": man.get("package"),
            "edited_user_files": edited,
        }

    loaded = {}

    def check_models():
        import numpy as np

        res = {}
        t = time.time()
        from ai.measurement.metric_depth import MetricDepth
        from ai.service.pipeline import SERVICE_DEPTH_MODEL

        MetricDepth(SERVICE_DEPTH_MODEL, device=dev)
        res["depth_load_sec"] = round(time.time() - t, 2)
        print(f"  AI 2 깊이 모델: {res['depth_load_sec']}초")
        t = time.time()
        from ultralytics import YOLO

        m = YOLO(str(ce.SEG_WEIGHTS))
        m.predict(
            np.zeros((640, 640, 3), np.uint8), device=0 if dev == "cuda" else "cpu", verbose=False
        )
        res["seg_load_predict_sec"] = round(time.time() - t, 2)
        res["seg_classes"] = len(m.names)
        print(f"  AI 1 세그멘테이션: {res['seg_load_predict_sec']}초 (품목 {res['seg_classes']}개)")
        t = time.time()
        import torch
        from jimssak_ai1.reidentification.embedders import DinoBackbone, TrainedEmbedder

        name = torch.load(ce.REID_HEAD, map_location="cpu", weights_only=False)["backbone"]
        emb = TrainedEmbedder(
            DinoBackbone(name, "cuda:0" if dev == "cuda" else "cpu"), ce.REID_HEAD
        )
        z = emb.embed([np.full((120, 80, 3), 128, np.uint8)])
        res["reid_load_sec"] = round(time.time() - t, 2)
        res["reid_backbone"] = name
        res["reid_dim"] = int(z.shape[1])
        print(f"  AI 1 재식별({name}): {res['reid_load_sec']}초")
        loaded["ok"] = True
        return res

    def check_server():
        import httpx

        if not cfg["ANALYSIS_WORKER_KEY"]:
            raise RuntimeError("worker.env의 ANALYSIS_WORKER_KEY가 비어 있습니다")
        url = cfg["SERVER_URL"].rstrip("/") + "/api/v1/internal/analyses/selftest-not-a-job/video"
        r = httpx.get(url, headers={"X-Worker-Key": cfg["ANALYSIS_WORKER_KEY"]}, timeout=20)
        meaning = {
            404: "키 정상(없는 작업이라 404 — 의도한 결과)",
            401: "키가 틀림 — 백엔드 담당자에게 다시 확인",
            503: "백엔드에 분석기 연결이 꺼져 있음(백엔드의 ANALYSIS_WORKER_KEY가 비어 있음)",
        }
        msg = meaning.get(r.status_code, f"예상 밖 응답 {r.status_code}")
        print(f"  {cfg['SERVER_URL']} → {r.status_code}: {msg}")
        if r.status_code != 404:
            raise RuntimeError(msg)
        return {"status_code": r.status_code}

    def check_video():
        from jimssak_ai1.service_recognizer import recognize

        from ai.service.pipeline import analyze
        from ai.service.worker import default_measure

        v = a.video.expanduser().resolve()
        if not v.is_file():
            raise FileNotFoundError(v)
        t0 = time.time()
        rec = recognize(v)
        t1 = time.time()
        print(
            f"  인식(AI 1): {t1 - t0:.1f}초, 물건 {len(rec.confidences)}개, "
            f"표시 {len(rec.video.views)}개"
        )
        body = analyze(
            v,
            rec,
            default_measure(dev),
            analysis_id="selftest",
            video_id="selftest",
            region=cfg["REGION"],
        )
        t2 = time.time()
        total = t2 - t0
        print(f"  측정(AI 2): {t2 - t1:.1f}초 | 합계 {total:.1f}초 (백엔드 제한 {LIMIT_SEC}초)")
        res_path = ce.LOGS / f"selftest-result-{datetime.now():%Y%m%d-%H%M%S}.json"
        res_path.write_text(
            json.dumps(body, ensure_ascii=False, indent=1, default=str), encoding="utf-8"
        )
        items = body.get("items") or []
        for it in items[:30]:
            dims = it.get("dimensions_cm") or {}
            size = " x ".join(f"{v}" if v is not None else "?" for v in dims.values())
            print(
                f"    - {it.get('label_ko')}({it.get('label')}) {size} cm"
                f"{' [확인 필요]' if it.get('needs_review') else ''}"
            )
        print(f"  결과 파일: {res_path}")
        if total > LIMIT_SEC * 0.8:
            print(
                f"  [경고] 합계가 제한({LIMIT_SEC}초)의 80%를 넘습니다. "
                f"긴 영상은 시간 초과로 실패할 수 있어요"
            )
        return {
            "recognize_sec": round(t1 - t0, 1),
            "measure_sec": round(t2 - t1, 1),
            "total_sec": round(total, 1),
            "status": body.get("status"),
            "n_items": len(items),
            "n_groups": len(rec.confidences),
            "n_views": len(rec.video.views),
            "n_frames": len({x.frame_index for x in rec.video.views}),
            "result_file": str(res_path),
        }

    step("1 장치", check_device)
    step("2 파일", check_files)
    step("3 모델 불러오기", check_models)
    if a.skip_server:
        print("\n[4 서버·키] 건너뜀")
    else:
        step("4 서버·키", check_server)
    if a.video:
        step("5 영상 끝까지", check_video)
    out.write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print("\n" + ("모든 점검 통과" if rep["ok"] else "실패한 점검이 있습니다"))
    print(f"점검 기록: {out}")
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
