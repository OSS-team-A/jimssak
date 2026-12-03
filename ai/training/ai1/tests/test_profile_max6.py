"""max6 추가분 테스트: 새 품목(선반·행거·제습기) 학습 세트, 이어 배우기 설정, 프로필 일관성."""

import json
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jimssak_ai1.datasources.x5 import build_x5  # noqa: E402
from jimssak_ai1.label_draft import YOLOE_TO_CODE, known_codes  # noqa: E402
from jimssak_ai1.taxonomy import load_taxonomy  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_profile_max5 import _jpg, _link_tree, _profile, _x4  # noqa: E402

NEW = ["shelf", "clothes_rack", "dehumidifier"]


def test_new_codes_in_taxonomy():
    tax = load_taxonomy()
    for c in NEW:
        assert c in tax.codes and c not in tax.non_item_codes
    assert set(YOLOE_TO_CODE.values()) <= known_codes(tax.codes)


def test_build_x5_new_names_without_door(tmp_path):
    imgs = tmp_path / "own"
    imgs.mkdir()
    (imgs / "k1.jpg").write_bytes(_jpg(100, 50))
    sq = [10, 10, 40, 10, 40, 40, 10, 40]
    cats = ["clothes_rack", "dehumidifier", "shelf", "washing_machine", "chair"]
    coco = {
        "images": [{"id": 1, "file_name": "k1.jpg", "width": 100, "height": 50}],
        "categories": [{"id": i + 1, "name": n} for i, n in enumerate(cats)],
        "annotations": [
            {"id": i + 1, "image_id": 1, "category_id": i + 1, "segmentation": [sq]}
            for i in range(len(cats))
        ],
    }
    cj = tmp_path / "coco.json"
    cj.write_text(json.dumps(coco))
    out = tmp_path / "x6"
    st = build_x5(
        x4=_x4(tmp_path),
        out=out,
        homeobjects_zip=None,
        own=[{"coco": cj, "images": imgs, "repeat": 2, "prefix": "own_k_"}],
        add_names=NEW,
        link_tree=_link_tree,
    )
    assert st["names"] == ["sofa", "chair", "cabinet", *NEW]
    d = yaml.safe_load((out / "data.yaml").read_text())
    assert [d["names"][i] for i in range(6)] == st["names"]
    fed = json.loads((out / "fed_valid.json").read_text())
    assert fed["names"] == st["names"] and "own_k_k1__r0" not in fed["valid"]  # 다 라벨한 사진
    lab = (out / "labels" / "train" / "own_k_k1__r1.txt").read_text().splitlines()
    assert sorted(int(x.split()[0]) for x in lab) == [1, 3, 4, 5]  # chair·새 품목 3개
    assert st["own_labels"][0]["instances_dropped_not_in_names"] == {"washing_machine": 1}


def test_profile_max6_consistent_with_max4():
    a, b = _profile("max4"), _profile("max6")
    for k in ("lvis", "occlusion", "homeobjects", "tracking_bench", "matching_bench",
              "openimages", "fed_loss"):
        assert a[k] == b[k], k
    assert {k: v for k, v in a["reid"].items()} == {
        k: v for k, v in b["reid"].items() if k != "finetune"
    }
    assert not b["reid"]["finetune"]["enabled"]
    assert b["x5"]["enabled"] and not b["x5"]["door"] and b["x5"]["add_names"] == NEW
    (m6,) = b["seg_models"]
    assert m6["name"] == "yolo11m-seg" and m6["init_weights"].endswith(
        "B1_yolo11m-seg_occ_x4_best.pt"
    )
    assert {"lvis_seg_x4", "oi_test"} <= set(b["reuse_datasets"]["components"])
    names = [o["prefix"] for o in b["x5"]["own_labels"]]
    assert len(set(names)) == len(names)


@pytest.mark.skipif(
    not (ROOT / "models/trained/max4_20261128").is_dir(), reason="max4 가중치 없음(Git 제외)"
)
def test_profile_max6_start_weights_exist():
    b = _profile("max6")
    assert (ROOT / b["seg_models"][0]["init_weights"]).is_file()
