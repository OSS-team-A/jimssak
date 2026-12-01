"""max5 추가분 테스트: 학습 세트 lvis_seg_x5(문·직접 라벨), 문 시험, 구조물 목록 제외,
재식별 미세 조정."""

import json
import os
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jimssak_ai1.datasources.x5 import build_door_test, build_x5, homeobjects_door  # noqa: E402
from jimssak_ai1.taxonomy import load_taxonomy  # noqa: E402


def _link_tree(src: Path, dst: Path) -> int:
    dst.mkdir(parents=True, exist_ok=True)
    n = 0
    for f in src.iterdir():
        (dst / f.name).write_bytes(f.read_bytes())
        n += 1
    return n


def _jpg(w=64, h=48) -> bytes:
    _, b = cv2.imencode(".jpg", np.full((h, w, 3), 128, np.uint8))
    return b.tobytes()


def _homeobjects_zip(p: Path):
    names = {0: "bed", 1: "sofa", 7: "wardrobe", 9: "door"}
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("HomeObjects-3K.yaml", yaml.safe_dump({"names": names}))
        for split, stem, lines in [
            ("train", "room_1", ["9 0.5 0.5 0.2 0.6", "0 0.3 0.7 0.4 0.3"]),
            ("train", "room_2", ["1 0.5 0.5 0.3 0.3"]),  # 문 없음 → 학습에서 제외
            ("val", "room_3", ["9 0.4 0.5 0.2 0.8"]),
            ("val", "room_4", ["0 0.5 0.5 0.3 0.3"]),  # 문 없음 → 시험에서 문 neg
        ]:
            z.writestr(f"images/{split}/{stem}.jpg", _jpg())
            z.writestr(f"labels/{split}/{stem}.txt", "\n".join(lines) + "\n")


def _x4(root: Path) -> Path:
    x4 = root / "x4"
    (x4 / "images" / "train").mkdir(parents=True)
    (x4 / "labels" / "train").mkdir(parents=True)
    (x4 / "images" / "train" / "000000000001.jpg").write_bytes(_jpg())
    (x4 / "labels" / "train" / "000000000001.txt").write_text(
        "0 0.1 0.1 0.2 0.1 0.2 0.2\n"
    )
    names = ["sofa", "chair", "cabinet"]
    (x4 / "fed_valid.json").write_text(
        json.dumps({"names": names, "valid": {"000000000001": [0]}})
    )
    (x4 / "data.yaml").write_text(
        yaml.safe_dump(
            {
                "path": str(x4),
                "train": "images/train",
                "val": "/v",
                "test": "/t",
                "names": dict(enumerate(names)),
                "fed_valid": "fed_valid.json",
                "fed_unverified_weight": 0.0,
            }
        )
    )
    return x4


def _own(root: Path) -> tuple[Path, Path]:
    imgs = root / "own"
    imgs.mkdir()
    (imgs / "f1.jpg").write_bytes(_jpg(100, 50))
    sq = [10, 10, 40, 10, 40, 40, 10, 40]
    coco = {
        "images": [{"id": 1, "file_name": "f1.jpg", "width": 100, "height": 50}],
        "categories": [
            {"id": 1, "name": "chair"},
            {"id": 2, "name": "door"},
            {"id": 3, "name": "wardrobe"},
        ],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "segmentation": [sq]},
            {"id": 2, "image_id": 1, "category_id": 2, "segmentation": [sq]},
            {
                "id": 3,
                "image_id": 1,
                "category_id": 3,
                "segmentation": [sq],
            },  # 목록에 없음 → 버림
        ],
    }
    cj = root / "coco.json"
    cj.write_text(json.dumps(coco))
    return cj, imgs


def test_build_x5(tmp_path):
    hz = tmp_path / "ho.zip"
    _homeobjects_zip(hz)
    cj, imgs = _own(tmp_path)
    out = tmp_path / "x5"
    st = build_x5(
        x4=_x4(tmp_path),
        out=out,
        homeobjects_zip=hz,
        own=[{"coco": cj, "images": imgs, "repeat": 3}],
        add_names=["door"],
        link_tree=_link_tree,
    )
    assert st["names"] == ["sofa", "chair", "cabinet", "door"]
    d = yaml.safe_load((out / "data.yaml").read_text())
    assert d["names"][3] == "door" and d["fed_valid"] == "fed_valid.json"
    assert d["val"] == "/v" and d["fed_unverified_weight"] == 0.0
    fed = json.loads((out / "fed_valid.json").read_text())
    assert fed["names"] == st["names"]
    assert fed["valid"]["ho_room_1"] == [3]  # 문만 확인됨
    assert fed["valid"]["000000000001"] == [0]  # max4 표 유지
    assert (
        "ho_room_2" not in fed["valid"]
        and not (out / "images" / "train" / "ho_room_2.jpg").exists()
    )
    lab = (out / "labels" / "train" / "ho_room_1.txt").read_text().split()
    assert lab[0] == "3" and len(lab) == 9  # 사각형 4점, 침대 상자는 버림
    own = sorted(p.name for p in (out / "labels" / "train").glob("own_*"))
    assert own == ["own_f1__r0.txt", "own_f1__r1.txt", "own_f1__r2.txt"]
    ol = (out / "labels" / "train" / "own_f1__r0.txt").read_text().splitlines()
    assert sorted(line.split()[0] for line in ol) == [
        "1",
        "3",
    ]  # chair, door (wardrobe 버림)
    assert st["own_labels"][0]["instances_dropped_not_in_names"] == {"wardrobe": 1}


def test_door_test(tmp_path):
    hz = tmp_path / "ho.zip"
    _homeobjects_zip(hz)
    st = build_door_test(homeobjects_zip=hz, out=tmp_path / "dt")
    assert st["images"] == 2 and st["images_with_door"] == 1
    meta = json.loads((tmp_path / "dt" / "door_test_meta.json").read_text())
    assert meta["ho_room_3.jpg"]["pos"] == ["door"]
    assert meta["ho_room_4.jpg"]["neg"] == ["door"]


def test_homeobjects_requires_door(tmp_path):
    hz = tmp_path / "bad.zip"
    with zipfile.ZipFile(hz, "w") as z:
        z.writestr("HomeObjects-3K.yaml", yaml.safe_dump({"names": {0: "bed"}}))
    with pytest.raises(RuntimeError):
        homeobjects_door(hz, "train", tmp_path / "i", tmp_path / "l", 0)


def test_door_is_structure_not_item(tmp_path):
    tax = load_taxonomy()
    assert "door" in tax.codes and tax.non_item_codes == {"door"}
    from jimssak_ai1.common import write_csv
    from jimssak_ai1.pipeline import ITEM_FIELDS
    from jimssak_ai1.video_items import build_item_json

    run = tmp_path / "run"
    run.mkdir()
    rows = []
    for k, cat in enumerate(["door", "chair"], 1):
        r = dict.fromkeys(ITEM_FIELDS, "")
        r.update(
            pred_item_id=f"T{k:05d}",
            category=cat,
            status="confirmed",
            mean_conf="0.8",
            first_time_sec="0",
            last_time_sec="1",
            track_ids=str(k),
            n_frames="10",
            rep_images="",
            rep_frame_idx="0",
            rep_time_sec="0",
        )
        rows.append(r)
    write_csv(run / "items.csv", rows, ITEM_FIELDS)
    (run / "frames.jsonl").write_text("", encoding="utf-8")
    doc = build_item_json(
        run_dir=run,
        items_csv=run / "items.csv",
        video_id="v",
        model_label="m",
        emb_ref=None,
        emb_keys=None,
        out_path=tmp_path / "items.json",
    )
    assert [i["class_name"] for i in doc["items"]] == ["chair"]
    assert [e["class_name"] for e in doc["excluded_structure"]] == ["door"]


@pytest.mark.skipif(
    not (
        Path.home()
        / ".cache"
        / "huggingface"
        / "hub"
        / "models--timm--vit_base_patch14_dinov2.lvd142m"
    ).is_dir(),
    reason="DINOv2 ViT-B 캐시 없음",
)
def test_reid_finetune_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    import torch
    from jimssak_ai1.reidentification.embedders import DinoBackbone, TrainedEmbedder
    from jimssak_ai1.reidentification.train_reid import train_finetune

    abo = tmp_path / "abo"
    (abo / "img").mkdir(parents=True)
    rows = []
    rng = np.random.default_rng(0)
    for it in range(4):
        for j in range(3):
            p = f"img/i{it}_{j}.jpg"
            col = (it * 60 % 255, 80 + j * 20, 200 - it * 40)
            im = np.full((40, 40, 3), col, np.uint8) + rng.integers(
                0, 20, (40, 40, 3), dtype=np.uint8
            )
            cv2.imwrite(str(abo / p), im)
            rows.append(
                {
                    "item_id": f"I{it}",
                    "image_id": f"{it}_{j}",
                    "path": p,
                    "split": "train" if it < 3 else "val",
                    "product_type": "CHAIR",
                }
            )
    rows += [
        dict(r, split="val", item_id="I0", image_id=r["image_id"] + "v")
        for r in rows[:2]
    ]
    import csv

    with open(abo / "abo_manifest.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    bb = DinoBackbone("vit_base_patch14_dinov2.lvd142m", "cpu")
    before = {
        k: v.clone() for k, v in bb.model.state_dict().items() if "blocks.11." in k
    }
    cfg = {
        "embed_dim": 32,
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "margin": 0.2,
        "epochs": 1,
        "patience": 2,
        "batch_items": 2,
        "imgs_per_item": 2,
        "same_type_batch_prob": 0.5,
        "finetune": {
            "enabled": True,
            "unfreeze_blocks": 1,
            "epochs": 1,
            "workers": 0,
            "backbone_lr": 1e-3,
        },
    }
    res = train_finetune(bb=bb, abo_root=abo, out_dir=tmp_path / "reid", cfg=cfg)
    assert res["backbone_frozen"] is False and res["finetuned_blocks"] == 1
    ck = torch.load(
        tmp_path / "reid" / "best.pt", map_location="cpu", weights_only=False
    )
    assert ck["backbone_state"] and all(
        k.startswith(("blocks.11.", "norm.")) for k in ck["backbone_state"]
    )
    # 공유 백본은 그대로(기준선 결과가 바뀌면 안 됨)
    for k, v in before.items():
        assert torch.equal(bb.model.state_dict()[k], v)
    emb = TrainedEmbedder(bb, tmp_path / "reid" / "best.pt")
    assert emb.finetuned_blocks == 1 and emb.bb is not bb
    z = emb.embed([np.full((40, 40, 3), 90, np.uint8)])
    assert z.shape == (1, 32) and abs(float(np.linalg.norm(z)) - 1) < 1e-4
    assert os.path.getsize(tmp_path / "reid" / "best.pt") < 200 * 2**20


def _profile(name):
    return yaml.safe_load(
        (ROOT / "configs" / "profiles" / f"{name}.yaml").read_text(encoding="utf-8")
    )


def test_profile_max5_consistent_with_max4():
    a, b = _profile("max4"), _profile("max5")
    for k in (
        "lvis",
        "occlusion",
        "homeobjects",
        "tracking_bench",
        "matching_bench",
        "openimages",
        "fed_loss",
    ):
        assert a[k] == b[k], k
    ra = {k: v for k, v in a["reid"].items()}
    rb = {k: v for k, v in b["reid"].items() if k != "finetune"}
    assert ra == rb  # 재식별 데이터·헤드 설정은 같고 미세 조정만 추가
    assert b["reid"]["finetune"]["enabled"] and b["x5"]["enabled"] and b["x5"]["door"]
    assert [m["name"] for m in b["seg_models"]] == ["yolo11m-seg"]
    m4 = next(m for m in a["seg_models"] if m["name"] == "yolo11m-seg")
    m5 = b["seg_models"][0]
    assert {k: v for k, v in m4.items() if k != "tag_suffix"} == {
        k: v for k, v in m5.items() if k != "tag_suffix"
    }
    assert set(a["reuse_datasets"]["components"]) < set(
        b["reuse_datasets"]["components"]
    )
    assert {"lvis_seg_x4", "oi_test"} <= set(b["reuse_datasets"]["components"])


@pytest.mark.skipif(
    not (ROOT / "models/trained/max4_20261128").is_dir(),
    reason="max4 가중치 없음(Git 제외)",
)
def test_profile_max5_files():
    import hashlib

    b = _profile("max5")
    cp = b["compare_previous"]
    for pth in [*cp["detection"].values(), cp["reid_head"], cp["wood"]]:
        assert (ROOT / pth).is_file(), pth
    man = json.loads(
        (ROOT / "models/trained/max4_20261128/WEIGHTS_MANIFEST.json").read_text(
            encoding="utf-8"
        )
    )
    for name, m in man["files"].items():
        assert (
            hashlib.sha256(
                (ROOT / "models/trained/max4_20261128" / name).read_bytes()
            ).hexdigest()
            == m["sha256"]
        )
    assert man["files"]["B1_yolo11m-seg_occ_x4_best.pt"]["sha256"].startswith("d4fd27")
    for o in b["x5"]["own_labels"]:
        assert (ROOT / o["coco"]).is_file() and (ROOT / o["images"]).is_dir()
