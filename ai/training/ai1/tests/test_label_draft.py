"""라벨 초안 도구 테스트 (모델 없이: 합성 그림·합성 labelme JSON)."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jimssak_ai1.common import write_csv  # noqa: E402
from jimssak_ai1.label_draft import (  # noqa: E402
    DEFAULTS,
    apply_review,
    labelme_doc,
    labelme_to_coco,
    mask_to_polygons,
    merge_candidates,
)
from jimssak_ai1.taxonomy import load_taxonomy  # noqa: E402

CODES = load_taxonomy(ROOT / "configs" / "taxonomy.yaml").codes


def test_merge_keeps_best_and_records_alts():
    cands = [
        {"code": "refrigerator", "conf": 0.4, "box": [0, 0, 100, 200], "src": "ours"},
        {"code": "door", "conf": 0.7, "box": [2, 1, 101, 199], "src": "yoloe"},
        {"code": "chair", "conf": 0.5, "box": [300, 300, 350, 380], "src": "ours"},
    ]
    out = merge_candidates(cands, 0.7)
    assert [o["code"] for o in out] == ["door", "chair"]
    assert out[0]["alts"] == ["ours:refrigerator 0.40"]


def test_mask_to_polygons_drops_tiny_parts():
    m = np.zeros((200, 200), np.uint8)
    m[20:120, 20:120] = 1  # 큰 조각
    m[150:190, 150:190] = 1  # 가림으로 나뉜 두 번째 조각(16%) → 유지
    m[5:8, 190:193] = 1  # 잡음 → 버림
    polys = mask_to_polygons(m, DEFAULTS)
    assert len(polys) == 2


def _setup(tmp: Path):
    root = tmp / "fr"
    (root / "train").mkdir(parents=True)
    rows = []
    for k, reviewed in enumerate([True, False]):
        name = f"s1_f{k:06d}.jpg"
        cv2.imwrite(str(root / "train" / name), np.zeros((100, 200, 3), np.uint8))
        sq = lambda x: [[x, 10], [x + 30, 10], [x + 30, 60], [x, 60]]  # noqa: E731
        shapes = [
            {
                "label": "refrigerator",
                "points": sq(10),
                "group_id": 0,
                "description": "d",
                "shape_type": "polygon",
                "flags": {},
            },
            {
                "label": "sofa",
                "points": sq(60),
                "group_id": 1,
                "description": "d",
                "shape_type": "polygon",
                "flags": {},
            },
            {
                "label": "sofa",
                "points": sq(100),
                "group_id": 1,
                "description": "d",
                "shape_type": "polygon",
                "flags": {},
            },
            {
                "label": "lamp",
                "points": sq(150),
                "group_id": 2,
                "description": "d",
                "shape_type": "polygon",
                "flags": {},
            },
        ]
        doc = labelme_doc(name, 100, 200, shapes, {"reviewed": reviewed})
        (root / "train" / f"s1_f{k:06d}.json").write_text(
            json.dumps(doc), encoding="utf-8"
        )
        rows.append(
            {
                "file": f"train/{name}",
                "split": "train",
                "session_id": "s1",
                "room_id": "r1",
                "group_id": "",
                "frame_idx": k,
                "time_sec": k,
                "width": 200,
                "height": 100,
                "sharpness": 1,
            }
        )
    write_csv(root / "frames_manifest.csv", rows, list(rows[0]))
    return root


def test_apply_review_relabel_delete(tmp_path):
    root = _setup(tmp_path)
    (root / "_review").mkdir()
    st = apply_review(
        root,
        {
            "s1_f000000.jpg": {
                "relabel": {"0": "door"},
                "delete": [2],
                "note": "냉장고 아니고 문",
            }
        },
        sam_weights=Path("unused.pt"),
        taxonomy_codes=CODES,
        reviewer="reviewer1",
    )
    assert st["relabel"] == 1 and st["delete"] == 1 and st["add"] == 0
    doc = json.loads((root / "train" / "s1_f000000.json").read_text(encoding="utf-8"))
    assert [s["label"] for s in doc["shapes"]] == ["door", "sofa", "sofa"]
    assert doc["jimssak"]["checked_by"] == "reviewer1"
    assert doc["flags"] == {"reviewed": True}  # 사람 검수 표시는 건드리지 않음
    with pytest.raises(SystemExit):  # 두 번 반영 금지
        apply_review(
            root, {"s1_f000000.jpg": {"delete": [1]}}, Path("x"), CODES, "reviewer1"
        )
    with pytest.raises(SystemExit):  # 목록에 없는 이름 거부
        apply_review(
            root,
            {"s1_f000001.jpg": {"relabel": {"0": "fridge"}}},
            Path("x"),
            CODES,
            "c",
        )


def test_to_coco_only_reviewed_and_groups(tmp_path):
    root = _setup(tmp_path)
    coco, rep = labelme_to_coco(root, CODES)
    assert rep["reviewed"] == 1 and rep["not_reviewed"] == ["train/s1_f000001.jpg"]
    names = {c["id"]: c["name"] for c in coco["categories"]}
    labs = sorted(names[a["category_id"]] for a in coco["annotations"])
    assert labs == ["lamp", "refrigerator", "sofa"]  # 소파 두 조각은 한 물건
    sofa = next(a for a in coco["annotations"] if names[a["category_id"]] == "sofa")
    assert len(sofa["segmentation"]) == 2


def test_extra_labels_and_yolo_conversion(tmp_path):
    root = _setup(tmp_path)
    (root / "_review").mkdir()
    apply_review(
        root, {"s1_f000000.jpg": {"relabel": {"0": "pc_tower"}}}, Path("x"), CODES, "c"
    )
    coco, _ = labelme_to_coco(root, CODES)
    assert "pc_tower" in {c["name"] for c in coco["categories"]}
    coco2, rep = labelme_to_coco(root, CODES, extra_as_other=True)
    assert rep["extra_to_other"] == 1
    cj = tmp_path / "coco.json"
    cj.write_text(json.dumps(coco2), encoding="utf-8")
    sys.path.insert(0, str(ROOT / "data_tools"))
    import cvat_coco_to_yolo

    cvat_coco_to_yolo.main(
        ["--coco", str(cj), "--frames-root", str(root), "--out", str(tmp_path / "ds")]
    )
    lines = (
        (tmp_path / "ds" / "labels" / "train" / "s1_f000000.txt")
        .read_text()
        .splitlines()
    )
    assert len(lines) == 2  # sofa + lamp (pc_tower→other 은 학습 제외 = 배경)


def test_mattress_on_bed_is_folded():
    from jimssak_ai1.label_draft import fold_mattress

    objs = [
        {
            "code": "bed",
            "conf": 0.8,
            "box": [0, 0, 200, 200],
            "src": "ours",
            "alts": [],
        },
        {
            "code": "mattress",
            "conf": 0.4,
            "box": [10, 50, 190, 150],
            "src": "yoloe",
            "alts": [],
        },
        {
            "code": "mattress",
            "conf": 0.5,
            "box": [300, 0, 400, 50],
            "src": "ours",
            "alts": [],
        },
    ]
    out = fold_mattress(objs, 0.5)
    assert [o["code"] for o in out] == ["bed", "mattress"]  # 바닥 매트리스는 남김
    assert out[0]["alts"] == ["yoloe:mattress 0.40"]


def test_apply_review_merge(tmp_path):
    root = _setup(tmp_path)
    (root / "_review").mkdir()
    st = apply_review(
        root,
        {"s1_f000000.jpg": {"relabel": {"1": "cabinet"}, "merge": [[1, 2]]}},
        Path("x"),
        CODES,
        "c",
    )
    assert st["merge"] == 1
    doc = json.loads((root / "train" / "s1_f000000.json").read_text(encoding="utf-8"))
    assert [(s["label"], s["group_id"]) for s in doc["shapes"]] == [
        ("refrigerator", 0),
        ("cabinet", 1),
        ("cabinet", 1),
        ("cabinet", 1),
    ]
