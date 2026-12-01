"""max3(max3) 변경 점검: 프로필 일관성, 드문 품목 반복, 실제 물체 가림막, 재식별 가림 증강, 정상
가구 음성 예시."""

import csv
import random
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jimssak_ai1.datasources import occlusion as occ  # noqa: E402
from jimssak_ai1.datasources.wood_damage import add_abo_negatives  # noqa: E402
from jimssak_ai1.reidentification.train_reid import augment  # noqa: E402


def _load(name):
    return yaml.safe_load(
        (ROOT / "configs" / "profiles" / f"{name}.yaml").read_text(encoding="utf-8")
    )


def _square_label(path: Path, cls: int, x0, y0, x1, y1):
    path.parent.mkdir(parents=True, exist_ok=True)
    pts = [x0, y0, x1, y0, x1, y1, x0, y1]
    with open(path, "a", encoding="utf-8") as f:
        f.write(f"{cls} " + " ".join(f"{v:.4f}" for v in pts) + "\n")


class TestProfileMax3(unittest.TestCase):
    """max 전처리 재사용·같은 테스트 비교의 전제: 데이터에 영향을 주는 설정이 max와 같아야 한다."""

    def test_data_settings_match_max(self):
        a, b = _load("max"), _load("max3")
        self.assertEqual(a["lvis"], b["lvis"])
        for k in ("product_types", "min_images_per_item", "max_items", "split", "backbone"):
            self.assertEqual(a["reid"][k], b["reid"][k], k)
        self.assertEqual(
            a["damage"]["crack_model"].get("max_train_images"),
            b["damage"]["crack_model"].get("max_train_images"),
        )
        self.assertEqual(a["homeobjects"]["val_fraction"], b["homeobjects"]["val_fraction"])
        for k in ("coated", "vsb_shards", "vsb_negative_keep_prob", "split"):
            self.assertEqual(a["damage"]["wood_defect"][k], b["damage"]["wood_defect"][k], k)
        self.assertEqual(a["occlusion"]["train_fraction"], b["occlusion"]["train_fraction"])
        self.assertEqual(a["occlusion"]["seed"], b["occlusion"]["seed"])

    def test_not_heavier_than_max(self):
        names = {m["name"] for m in _load("max3")["seg_models"]}
        self.assertTrue(names <= {"yolo11s-seg", "yolo11m-seg"}, names)

    @unittest.skipUnless(
        (ROOT / "models/trained/max_20261126").is_dir(),
        "max 가중치 폴더 없음(가중치는 Git에 올리지 않음 — 서버 전달 묶음에만 포함)",
    )
    def test_previous_weights_present(self):
        cp = _load("max3")["compare_previous"]
        paths = list(cp["detection"].values()) + [cp["reid_head"], cp["wood"]]
        for p in paths:
            self.assertTrue((ROOT / p).is_file(), p)


class TestRepeatFactor(unittest.TestCase):
    def test_rare_class_repeated(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            # 클래스 0: 100장 중 100장, 클래스 1: 100장 중 1장
            for i in range(100):
                (d / f"{i:03d}.txt").write_text(
                    "0 0 0 1 0 1 1\n" + ("1 0 0 1 0 1 1\n" if i == 0 else ""), encoding="utf-8"
                )
            r, f = occ.repeat_factors(d, 2, t=0.03, max_repeat=3.0)
            self.assertAlmostEqual(f[1], 0.01)
            self.assertAlmostEqual(r["000"], min(3.0, (0.03 / 0.01) ** 0.5))
            self.assertEqual(r["050"], 1.0)


def _fake_dataset(base: Path, n_train=6, n_test=3):
    import cv2

    for split, n in (("train", n_train), ("val", 1), ("test", n_test)):
        (base / "images" / split).mkdir(parents=True, exist_ok=True)
        for i in range(n):
            img = np.full((120, 160, 3), 128, np.uint8)
            cv2.imwrite(str(base / "images" / split / f"{i:012d}.jpg"), img)
            _square_label(
                base / "labels" / split / f"{i:012d}.txt", 0 if i else 1, 0.1, 0.1, 0.9, 0.9
            )
    (base / "data.yaml").write_text(
        yaml.safe_dump(
            {
                "path": str(base),
                "train": "images/train",
                "val": "images/val",
                "test": "images/test",
                "names": {0: "sofa", 1: "box"},
            }
        ),
        encoding="utf-8",
    )


def _fake_bank(n=5):
    bank = []
    for k in range(n):
        a = np.zeros((40, 50), np.float32)
        a[5:35, 5:45] = 1.0
        bank.append(
            {"bgr": np.full((40, 50, 3), 30 * k, np.uint8), "alpha": a, "category": "towel"}
        )
    return bank


class TestRealOccluders(unittest.TestCase):
    def test_occlude_with_real_bank(self):
        with tempfile.TemporaryDirectory() as t:
            base = Path(t) / "ds"
            _fake_dataset(base)
            img = np.full((120, 160, 3), 128, np.uint8)
            lp = base / "labels" / "train" / f"{1:012d}.txt"
            hits = 0
            for seed in range(10):
                out, info = occ.occlude_image(
                    img, lp, random.Random(seed), bank=_fake_bank(), real_prob=1.0
                )
                if out is not None:
                    hits += 1
                    self.assertTrue(all(x["occluder"].startswith("real:") for x in info))
                    self.assertTrue(all(0.2 <= x["covered_fraction"] <= 0.7 for x in info))
            self.assertGreater(hits, 0)

    def test_default_has_no_occluder_field(self):
        with tempfile.TemporaryDirectory() as t:
            base = Path(t) / "ds"
            _fake_dataset(base)
            img = np.full((120, 160, 3), 128, np.uint8)
            _, info = occ.occlude_image(
                img, base / "labels" / "train" / f"{1:012d}.txt", random.Random(0)
            )
            self.assertTrue(all("occluder" not in x for x in info))

    def test_build_sets_with_rfs_and_bank(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            base = t / "ds"
            _fake_dataset(base)
            st = occ.build_occlusion_sets(
                base=base,
                out_train=t / "tr",
                out_test=t / "te",
                train_fraction=1.0,
                seed=0,
                bank=_fake_bank(),
                real_prob=0.5,
                rfs={"threshold": 0.9, "max_repeat": 3},
            )
            names = {p.name for p in (t / "tr" / "images" / "train").glob("*")}
            self.assertTrue(
                any("_rfs" in n for n in names), names
            )  # 'box'(클래스 1)가 든 사진 반복
            self.assertGreater(st["rfs"]["extra_copies"], 0)
            for p in (t / "tr" / "images" / "train").glob("*"):
                self.assertTrue(
                    (t / "tr" / "labels" / "train" / (p.stem + ".txt")).is_file(), p.name
                )
            self.assertTrue((t / "te" / "occlusion_meta.json").is_file())
            rs = occ.build_real_occlusion_test(
                base=base, out_test=t / "real", bank=_fake_bank(), seed=0
            )
            self.assertEqual(rs["test_images"], 3)


class TestReidAugmentOcclusion(unittest.TestCase):
    def test_default_unchanged_and_occlusion_runs(self):
        im = (np.random.default_rng(0).random((64, 48, 3)) * 255).astype(np.uint8)
        a = augment(im, random.Random(3))
        b = augment(im, random.Random(3), min_scale=0.6, occlude_prob=0.0)
        self.assertTrue(np.array_equal(a, b))
        for seed in range(10):
            out = augment(im, random.Random(seed), min_scale=0.4, occlude_prob=1.0)
            self.assertEqual(out.dtype, np.uint8)
            self.assertLessEqual(out.shape[0], 64)
            self.assertLessEqual(out.shape[1], 48)


class TestAboNegatives(unittest.TestCase):
    def test_split_and_empty_labels(self):
        import cv2

        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            base = t / "wood"
            for sp in ("train", "val", "test_coated"):
                (base / "images" / sp).mkdir(parents=True)
                (base / "labels" / sp).mkdir(parents=True)
                cv2.imwrite(
                    str(base / "images" / sp / f"w_{sp}.jpg"), np.zeros((8, 8, 3), np.uint8)
                )
                (base / "labels" / sp / f"w_{sp}.txt").write_text(
                    "0 0.5 0.5 0.2 0.2\n", encoding="utf-8"
                )
            (base / "data.yaml").write_text(
                yaml.safe_dump(
                    {
                        "path": str(base),
                        "train": "images/train",
                        "val": "images/val",
                        "test_coated": "images/test_coated",
                        "names": {0: "hole"},
                    }
                ),
                encoding="utf-8",
            )
            abo = t / "abo"
            rows = []
            for i, sp in enumerate(["train"] * 4 + ["val"] * 2 + ["test"] * 3):
                p = f"images/{i:02d}.jpg"
                (abo / "images").mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(abo / p), np.zeros((8, 8, 3), np.uint8))
                rows.append({"path": p, "item_id": f"it{i}", "split": sp, "product_type": "CHAIR"})
            with open(abo / "abo_manifest.csv", "w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            st = add_abo_negatives(
                base=base, out=t / "out", abo_root=abo, counts={"train": 3, "val": 1, "test": 2}
            )
            self.assertEqual(
                st["abo_negatives_added"], {"train": 3, "val": 1, "test_abo_normal": 2}
            )
            data = yaml.safe_load((t / "out" / "data.yaml").read_text(encoding="utf-8"))
            self.assertEqual(data["test_abo_normal"], "images/test_abo_normal")
            for lp in (t / "out" / "labels" / "test_abo_normal").glob("*.txt"):
                self.assertEqual(lp.read_text(encoding="utf-8"), "")
            self.assertTrue((base / "images" / "train" / "w_train.jpg").is_file())  # 원본은 그대로
            self.assertEqual(len(list((base / "images" / "train").glob("*"))), 1)


class TestDatasetReuse(unittest.TestCase):
    """서버(Linux)에서 타는 'max 전처리 링크 재사용' 경로. Windows는 링크 권한이 없을 수 있어
    os.symlink를 흉내 낸다."""

    def _ctx(self, t: Path, components):
        class C:
            pass

        c = C()
        c.root = t
        c.ds = t / "data" / "datasets" / "max3_x"
        c.p = {"reuse_datasets": {"from": "data/datasets/max_old", "components": components}}
        c.state = {}
        c.saved = 0

        def save():
            c.saved += 1

        c.save = save
        return c

    def test_reuse_links_and_records(self):
        import shutil
        from unittest import mock

        from jimssak_ai1 import orchestrator as orch

        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            old = t / "data" / "datasets" / "max_old" / "lvis_seg"
            old.mkdir(parents=True)
            (old / "data.yaml").write_text("names: {}\n", encoding="utf-8")
            c = self._ctx(t, ["lvis_seg", "abo"])
            with mock.patch.object(
                orch.os,
                "symlink",
                lambda src, dst, target_is_directory=False: shutil.copytree(src, dst),
            ):
                self.assertTrue(orch._reuse_component(c, "lvis_seg", "data.yaml"))
                self.assertTrue((c.ds / "lvis_seg" / "data.yaml").is_file())
                self.assertIn("max_old", c.state["dataset_reuse"]["lvis_seg"])
                # 이미 있으면 다시 하지 않음
                self.assertFalse(orch._reuse_component(c, "lvis_seg", "data.yaml"))
                # 이전 폴더에 없는 구성요소 → 기록 남기고 새로 만들도록 False
                self.assertFalse(orch._reuse_component(c, "abo", "abo_manifest.csv"))
                self.assertIn("새로 만듦", c.state["dataset_reuse"]["abo"])
                # 목록에 없는 구성요소는 건드리지 않음
                self.assertFalse(orch._reuse_component(c, "wood_damage", "data.yaml"))
                self.assertNotIn("wood_damage", c.state["dataset_reuse"])


if __name__ == "__main__":
    unittest.main()
