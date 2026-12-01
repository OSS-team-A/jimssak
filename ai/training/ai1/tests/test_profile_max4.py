"""max4(max4) 변경 점검: 라벨 누락 보정(픽셀 출처 추적·손실 가중치·확인 품목 규칙), Open Images
변환·선택, 프로필."""

import json
import sys
import tempfile
import unittest
import zipfile
from copy import copy
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jimssak_ai1.datasources import openimages_seg as ois  # noqa: E402
from jimssak_ai1.datasources.fed_labels import lvis_valid_table  # noqa: E402
from jimssak_ai1.detection import fed_train as ft  # noqa: E402
from jimssak_ai1.taxonomy import load_taxonomy  # noqa: E402


def _load(name):
    return yaml.safe_load(
        (ROOT / "configs" / "profiles" / f"{name}.yaml").read_text(encoding="utf-8")
    )


COLORS = [(0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255), (255, 0, 255), (255, 255, 0)]


def _color_dataset(root: Path, n=6):
    import cv2

    (root / "images" / "train").mkdir(parents=True)
    (root / "labels" / "train").mkdir(parents=True)
    for i in range(n):
        img = np.zeros((96, 128, 3), np.uint8)
        img[:] = COLORS[i]
        cv2.imwrite(str(root / "images" / "train" / f"{i:012d}.png"), img)
        (root / "labels" / "train" / f"{i:012d}.txt").write_text(
            f"{i % 2} 0.2 0.2 0.8 0.2 0.8 0.8 0.2 0.8\n", encoding="utf-8"
        )


class TestPixelProvenance(unittest.TestCase):
    """모자이크·회전·크기변경·뒤집기 뒤에도 픽셀 출처 코드가 실제 원본 사진과 일치해야 한다."""

    def test_mosaic_codes_match_source_colors(self):
        from ultralytics.cfg import get_cfg
        from ultralytics.data.dataset import YOLODataset

        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            _color_dataset(root)
            hyp = get_cfg(
                overrides={
                    "hsv_h": 0.0,
                    "hsv_s": 0.0,
                    "hsv_v": 0.0,
                    "mosaic": 1.0,
                    "degrees": 10.0,
                    "scale": 0.5,
                    "translate": 0.1,
                    "fliplr": 0.5,
                }
            )
            ds = YOLODataset(
                img_path=str(root / "images" / "train"),
                imgsz=128,
                augment=True,
                hyp=copy(hyp),
                data={"names": {0: "a", 1: "b"}, "channels": 3},
                task="segment",
            )
            ds.__class__ = ft.FedYOLODataset
            valid = {f"{i:012d}": ([0] if i % 2 else [0, 1]) for i in range(6)}
            ds._fed_setup({"names": ["a", "b"], "valid": valid}, copy(hyp))
            checked = good = 0
            for k in range(12):
                s = ds[k % len(ds)]
                img = s["img"].numpy().transpose(1, 2, 0)  # Format: RGB(bgr=0) CHW
                fm = s["fed_map"].numpy()
                self.assertEqual(fm.shape, img.shape[:2])
                for code, vec in s["fed_codes"].items():
                    self.assertEqual(code % 255, code)
                    idx = code  # 6장 < 255 → 코드 = 데이터셋 순번
                    self.assertTrue(np.array_equal(vec, ds.fed_vecs[idx]))
                    ys, xs = np.nonzero(fm == code)
                    if len(ys) == 0:
                        continue
                    sel = np.linspace(0, len(ys) - 1, min(200, len(ys))).astype(int)
                    stem = Path(ds.im_files[idx]).stem
                    col_bgr = np.array(COLORS[int(stem)])
                    px = img[ys[sel], xs[sel]][:, ::-1].astype(int)  # RGB → BGR
                    ok = np.abs(px - col_bgr).max(axis=1) <= 40
                    checked += len(sel)
                    good += int(ok.sum())
            self.assertGreater(checked, 500)
            self.assertGreater(good / checked, 0.97, (good, checked))

    def test_mixup_rejected(self):
        from ultralytics.cfg import get_cfg
        from ultralytics.data.dataset import YOLODataset

        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            _color_dataset(root, 2)
            hyp = get_cfg(overrides={"mixup": 0.5})
            ds = YOLODataset(
                img_path=str(root / "images" / "train"),
                imgsz=128,
                augment=True,
                hyp=copy(get_cfg()),
                data={"names": {0: "a", 1: "b"}, "channels": 3},
                task="segment",
            )
            ds.__class__ = ft.FedYOLODataset
            with self.assertRaises(ValueError):
                ds._fed_setup({"names": ["a", "b"], "valid": {}}, copy(hyp))


class TestLossWeight(unittest.TestCase):
    def test_anchor_validity_lookup(self):
        fm = torch.full((2, 64, 64), 255, dtype=torch.uint8)
        fm[0, :, :32] = 3  # 왼쪽 절반 = 사진 코드 3
        fm[1] = 7
        lut = torch.ones(2, 256, 2, dtype=torch.bool)
        lut[0, 3] = torch.tensor([True, False])
        lut[1, 7] = torch.tensor([False, False])
        feats = [torch.zeros(2, 1, 8, 8), torch.zeros(2, 1, 4, 4)]  # stride 8, 16
        v = ft.anchor_validity(fm, lut, feats, torch.tensor([8.0, 16.0]))
        self.assertEqual(tuple(v.shape), (2, 64 + 16, 2))
        # 사진 0: 왼쪽 앵커(x<32)는 품목1 확인 안 됨, 오른쪽(빈 영역 255)은 모두 확인
        self.assertFalse(bool(v[0, 0, 1]))  # (x=4,y=4)
        self.assertTrue(bool(v[0, 7, 1]))  # (x=60,y=4)
        self.assertFalse(bool(v[1].any()))

    def test_masked_bce(self):
        b = ft._MaskedBCE(unverified_weight=0.25)
        pred = torch.zeros(1, 3, 2)
        target = torch.tensor([[[0.0, 0.0], [0.9, 0.0], [0.0, 0.0]]])
        base = torch.nn.functional.binary_cross_entropy_with_logits(pred, target, reduction="none")
        b.weight = torch.tensor([[[True, False], [False, False], [True, True]]])
        out = b(pred, target)
        self.assertAlmostEqual(
            float(out[0, 0, 1]), float(base[0, 0, 1]) * 0.25, places=6
        )  # 확인 안 됨 음성
        self.assertAlmostEqual(
            float(out[0, 1, 0]), float(base[0, 1, 0]), places=6
        )  # 정답 양성은 그대로
        self.assertAlmostEqual(
            float(out[0, 2, 1]), float(base[0, 2, 1]), places=6
        )  # 확인됨 음성 그대로
        b.weight = None
        self.assertTrue(torch.allclose(b(pred, target), base))

    def test_base_stem(self):
        self.assertEqual(ft.base_stem("000000123456_rfs2_occ"), "000000123456")
        self.assertEqual(ft.base_stem("oi_0a1b2c3d4e5f6789"), "oi_0a1b2c3d4e5f6789")


class TestFedRule(unittest.TestCase):
    def _fake(self, t: Path):
        tax = load_taxonomy()
        cats = [
            {"id": 1, "name": "cabinet"},
            {"id": 2, "name": "cupboard"},
            {"id": 3, "name": "mirror"},
            {"id": 4, "name": "chair"},
        ]
        imgs = [
            {
                "id": 11,
                "neg_category_ids": [1],
                "not_exhaustive_category_ids": [],
            },  # 수납장 확인(없음)
            {
                "id": 12,
                "neg_category_ids": [],
                "not_exhaustive_category_ids": [3],
            },  # 거울 라벨 일부만
            {
                "id": 13,
                "neg_category_ids": [],
                "not_exhaustive_category_ids": [],
            },  # 거울 라벨 빠짐없음
            {
                "id": 14,
                "neg_category_ids": [1],
                "not_exhaustive_category_ids": [2],
            },  # 찬장 라벨 일부만
        ]
        anns = [
            {"image_id": 12, "category_id": 3},
            {"image_id": 13, "category_id": 3},
            {"image_id": 14, "category_id": 2},
        ]
        zp = t / "lvis.json.zip"
        with zipfile.ZipFile(zp, "w") as z:
            z.writestr(
                "lvis.json", json.dumps({"categories": cats, "images": imgs, "annotations": anns})
            )
        ds = t / "lvis_seg"
        (ds / "images" / "train").mkdir(parents=True)
        for i in (11, 12, 13, 14, 99):
            (ds / "images" / "train" / f"{i:012d}.jpg").write_bytes(b"x")
        (ds / "data.yaml").write_text(
            yaml.safe_dump({"names": {0: "chair", 1: "cabinet", 2: "mirror"}}), encoding="utf-8"
        )
        (ds / "dataset_stats.json").write_text(
            json.dumps({"coco_annotations_used": {"common_classes": ["chair"]}}), encoding="utf-8"
        )
        return tax, zp, ds

    def test_rule(self):
        with tempfile.TemporaryDirectory() as t:
            tax, zp, ds = self._fake(Path(t))
            v, st = lvis_valid_table(lvis_json_zips=[zp], lvis_ds=ds, tax=tax)
            self.assertEqual(v["000000000011"], [0, 1])  # 의자(공통) + 수납장(neg)
            self.assertEqual(v["000000000012"], [0])  # 거울 not_exhaustive → 확인 안 됨
            self.assertEqual(v["000000000013"], [0, 2])  # 거울 빠짐없음
            self.assertEqual(
                v["000000000014"], [0]
            )  # 수납장 neg지만 찬장이 라벨 일부만 → 확인 안 됨
            self.assertNotIn("000000000099", v)
            self.assertEqual(st["train_images_missing"], 1)


class TestOpenImages(unittest.TestCase):
    def test_polygon_roundtrip(self):
        import cv2

        m = np.zeros((120, 160), np.uint8)
        cv2.rectangle(m, (20, 30), (90, 100), 255, -1)
        p = ois.mask_to_polygon(m)
        r = np.zeros_like(m)
        cv2.fillPoly(r, [(p * [160, 120]).round().astype(np.int32)], 255)
        iou = ((r > 0) & (m > 0)).sum() / ((r > 0) | (m > 0)).sum()
        self.assertGreater(iou, 0.95)
        self.assertIsNone(ois.mask_to_polygon(np.zeros((50, 50), np.uint8)))

    def test_choose_rare_first_and_cap(self):
        rows = {f"a{i}": [{"code": "sofa"}] for i in range(10)}
        rows.update({f"b{i}": [{"code": "box"}, {"code": "sofa"}] for i in range(3)})
        ch = ois._choose(rows, cap=4, seed=0)
        self.assertEqual(sum(1 for i in ch if i.startswith("b")), 3)  # 드문 box 먼저 전부
        sofa = sum(1 for i in ch for r in rows[i] if r["code"] == "sofa")
        self.assertEqual(sofa, 4)  # box 사진 3장이 sofa 수에도 포함 → sofa 전용 1장만 추가

    def test_rotation_and_map(self):
        self.assertTrue(ois._rotation_ok("0.0"))
        self.assertTrue(ois._rotation_ok(""))
        self.assertFalse(ois._rotation_ok("90.0"))
        with self.assertRaises(ValueError):
            ois._mid_to_class({"sofa": ["/m/1"], "box": ["/m/1"]}, ["sofa", "box"])
        with self.assertRaises(ValueError):
            ois._mid_to_class({"piano": ["/m/1"]}, ["sofa"])


class TestProfileMax4(unittest.TestCase):
    def test_consistent_with_max3(self):
        a, b = _load("max3"), _load("max4")
        for k in ("lvis", "occlusion", "homeobjects", "tracking_bench", "matching_bench"):
            self.assertEqual(a[k], b[k], k)
        self.assertEqual(a["reid"], b["reid"])
        names = {m["name"] for m in b["seg_models"]}
        self.assertTrue(names <= {"yolo11s-seg", "yolo11m-seg"}, names)
        tags = [m["name"] + "_occ" + m.get("tag_suffix", "") for m in b["seg_models"]]
        self.assertEqual(len(set(tags)), len(tags))

    @unittest.skipUnless(
        (ROOT / "models/trained/max3_20261127").is_dir(),
        "max3 가중치 폴더 없음(가중치는 Git에 올리지 않음 — 서버 전달 묶음에만 포함)",
    )
    def test_previous_weights_and_classes(self):
        b = _load("max4")
        cp = b["compare_previous"]
        for pth in list(cp["detection"].values()) + [cp["reid_head"], cp["wood"]]:
            self.assertTrue((ROOT / pth).is_file(), pth)
        man = json.loads(
            (ROOT / "models/trained/max3_20261127/WEIGHTS_MANIFEST.json").read_text(
                encoding="utf-8"
            )
        )
        import hashlib

        for m in man:
            h = hashlib.sha256(
                (ROOT / "models/trained/max3_20261127" / m["path"]).read_bytes()
            ).hexdigest()
            self.assertEqual(h, m["sha256"], m["path"])
        codes = set(load_taxonomy().codes)
        for c in b["openimages"]["class_map"]:
            self.assertIn(c, codes)
        mids = [m for v in b["openimages"]["class_map"].values() for m in v]
        self.assertEqual(len(mids), len(set(mids)))


class TestBuildX4(unittest.TestCase):
    """_build_x4: 링크 세트 + 확인 품목 표 + data.yaml (Open Images 끔)."""

    def test_build(self):
        from jimssak_ai1 import orchestrator as orch

        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            tf = TestFedRule()
            tax, zp, ds_lvis = tf._fake(t)
            dsdir = t / "datasets" / "max4_x"
            dsdir.mkdir(parents=True)
            import shutil

            shutil.move(str(ds_lvis), str(dsdir / "lvis_seg"))
            base = dsdir / "lvis_seg"
            (base / "labels" / "train").mkdir(parents=True)
            (base / "images" / "val").mkdir(parents=True)
            for p in (base / "images" / "train").glob("*"):
                (base / "labels" / "train" / (p.stem + ".txt")).write_text(
                    "0 0 0 1 0 1 1\n", encoding="utf-8"
                )
            (base / "images" / "train" / "000000000011_rfs1.jpg").write_bytes(b"x")
            d = yaml.safe_load((base / "data.yaml").read_text(encoding="utf-8"))
            d.update(
                {
                    "path": str(base),
                    "train": "images/train",
                    "val": "images/val",
                    "test": "images/test",
                }
            )
            (base / "data.yaml").write_text(yaml.safe_dump(d), encoding="utf-8")
            cache = t / "cache"
            cache.mkdir()
            shutil.copy(zp, cache / "lvis_v1_val.json.zip")

            class C:
                pass

            c = C()
            c.ds, c.cache, c.tax = dsdir, cache, tax
            c.p = {
                "lvis": {"use_train_json": False},
                "fed_loss": {"enabled": True, "unverified_weight": 0.1},
                "openimages": {"enabled": False},
            }
            out = orch._build_x4(c)
            x4 = dsdir / "lvis_seg_x4"
            data = yaml.safe_load((x4 / "data.yaml").read_text(encoding="utf-8"))
            self.assertEqual(data["fed_valid"], "fed_valid.json")
            self.assertAlmostEqual(data["fed_unverified_weight"], 0.1)
            self.assertTrue(Path(data["val"]).is_absolute())
            self.assertEqual(out["x4"]["train_images_total"], 6)
            fv = json.loads((x4 / "fed_valid.json").read_text(encoding="utf-8"))
            self.assertEqual(fv["names"], ["chair", "cabinet", "mirror"])
            self.assertEqual(fv["valid"]["000000000011"], [0, 1])
            self.assertTrue((base / "images" / "train" / "000000000011.jpg").is_file())  # 원본 유지
            again = orch._build_x4(c)  # 두 번째는 다시 만들지 않음
            self.assertEqual(again["x4"]["train_images_total"], 6)


if __name__ == "__main__":
    unittest.main()
