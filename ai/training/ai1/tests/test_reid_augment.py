"""작은 ABO 이미지의 크롭 오류를 방지하는 회귀 테스트."""

import random
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from jimssak_ai1.reidentification.train_reid import augment


class TestReidAugment(unittest.TestCase):
    def test_small_and_boundary_sizes(self):
        for h, w in ((1, 1), (5, 256), (256, 5), (7, 256), (8, 8), (9, 9)):
            image = np.zeros((h, w, 3), dtype=np.uint8)
            for seed in range(20):
                with self.subTest(h=h, w=w, seed=seed):
                    out = augment(image, random.Random(seed))
                    self.assertGreater(out.shape[0], 0)
                    self.assertGreater(out.shape[1], 0)
                    self.assertLessEqual(out.shape[0], h)
                    self.assertLessEqual(out.shape[1], w)
                    self.assertEqual(out.dtype, np.uint8)


if __name__ == "__main__":
    unittest.main()
