"""천 가림·목재 손상·LLM 비교 모듈 단위 테스트 (네트워크·API 키 불필요)."""

import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from jimssak_ai1 import llm_compare as L  # noqa: E402
from jimssak_ai1.datasources import occlusion as O  # noqa: E402
from jimssak_ai1.datasources import wood_damage as W  # noqa: E402


def test_occlusion_keeps_full_label_and_covers_part(tmp_path):
    img = np.full((200, 300, 3), 128, np.uint8)
    lp = tmp_path / "a.txt"
    # 큰 사각형 물체 하나 (정규화 다각형)
    lp.write_text("0 0.2 0.2 0.8 0.2 0.8 0.8 0.2 0.8\n", encoding="utf-8")
    occ, info = O.occlude_image(img, lp, random.Random(0))
    assert occ is not None and info
    assert 0.2 <= info[0]["covered_fraction"] <= 0.7
    assert (occ != img).any()  # 사진은 바뀜
    assert lp.read_text(encoding="utf-8").startswith("0 0.2")  # 라벨은 그대로(전체 윤곽)


def test_wood_tile_boxes_map_and_drop():
    w, h = 2800, 1024
    crack = {"label": "Crack", "bb": [100 / w, 0.5, 20 / w, 0.4]}
    knot = {"label": "Live_Knot", "bb": [0.5, 0.5, 0.02, 0.05]}
    lines, amb = W._tile_boxes([crack, knot], 0, w, h)
    assert not amb and len(lines) == 1 and lines[0].startswith(str(W.CLASSES.index("crack")))
    lines, amb = W._tile_boxes(
        [{"label": "knot_with_crack", "bb": [0.05, 0.5, 0.02, 0.05]}], 0, w, h
    )
    assert amb  # 애매한 라벨 조각은 버림


def test_llm_ground_truth_and_score(tmp_path):
    meta = {
        "a.jpg": {"pos": ["chair"], "neg": ["sofa"], "not_exhaustive": []},
        "b.jpg": {"pos": ["lamp"], "neg": [], "not_exhaustive": ["lamp"]},
    }
    (tmp_path / "a.txt").write_text("0 0 0 1 0 1 1\n0 0 0 1 0 1 1\n", encoding="utf-8")
    (tmp_path / "b.txt").write_text("2 0 0 1 0 1 1\n", encoding="utf-8")
    names = ["chair", "sofa", "lamp"]
    gt = L.ground_truth(meta, tmp_path, names, names, ["a.jpg", "b.jpg"])
    assert gt["a.jpg"]["chair"] == {"present": True, "count": 2}
    assert gt["a.jpg"]["lamp"] == {"present": None, "count": None}  # 확인 안 된 품목은 채점 제외
    assert gt["b.jpg"]["lamp"] == {"present": True, "count": None}  # not_exhaustive → 개수 제외
    pred = {"a.jpg": {"chair": 1, "sofa": 1, "lamp": 5}, "b.jpg": {"lamp": 1}}
    s = L.score(gt, pred, names)
    assert (s["presence_TP"], s["presence_FP"], s["presence_FN"]) == (2, 1, 0)
    assert s["count_pairs"] == 2 and s["count_MAE"] == 1.0  # chair |1-2|, sofa |1-0|


def test_ask_llm_parses_structured_output_and_cost(tmp_path):
    img = tmp_path / "x.jpg"
    img.write_bytes(b"\xff\xd8fake")
    sent = {}

    def create(**kw):
        sent.update(kw)
        return SimpleNamespace(
            stop_reason="end_turn",
            model="claude-opus-5-5",
            usage=SimpleNamespace(
                input_tokens=1000,
                output_tokens=200,
                cache_read_input_tokens=0,
                cache_creation_input_tokens=0,
            ),
            content=[SimpleNamespace(type="text", text=json.dumps({"chair": 3, "sofa": 0}))],
        )

    client = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(create=create)))
    m = {
        "id": "claude-opus-5-5",
        "effort": "medium",
        "fallbacks": True,
        "price_per_mtok": {"input": 4.0, "output": 20.0},
    }
    r = L.ask_llm(client, m, img, ["chair", "sofa"])
    assert r["counts"] == {"chair": 3, "sofa": 0}
    assert sent["output_config"]["format"]["type"] == "json_schema"
    assert sent["fallbacks"] == "default" and sent["betas"] == ["server-side-fallback-2026-07-01"]
    assert (
        abs(L.cost_usd(r, {"claude-opus-5-5": m["price_per_mtok"]}) - (1000 * 4 + 200 * 20) / 1e6)
        < 1e-12
    )


def test_ask_llm_refusal_has_no_counts(tmp_path):
    img = tmp_path / "x.jpg"
    img.write_bytes(b"\xff\xd8fake")

    def create(**kw):
        return SimpleNamespace(
            stop_reason="refusal",
            model="claude-haiku-5-5",
            usage=SimpleNamespace(input_tokens=10, output_tokens=0),
            content=[],
        )

    client = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(create=create)))
    r = L.ask_llm(client, {"id": "claude-haiku-5-5"}, img, ["chair"])
    assert r["counts"] is None and r["error"] == "refusal"
    assert "fallbacks" not in r  # Haiku는 fallbacks 미사용
