"""히스토그램 평활화와 CTR 측정 테스트.

실행 (프로젝트 루트에서): uv run python -m unittest tests.test_equalize_ctr
"""

import unittest

import numpy as np
from PIL import Image

from service_modules.ai_processing import measure_ctr
from service_modules.image_processing import equalize_histogram


class TestEqualizeHistogram(unittest.TestCase):
    def setUp(self):
        # 밝기가 100~139에 몰린 저대비 영상
        rng = np.random.default_rng(0)
        self.low = Image.fromarray(rng.integers(100, 140, (64, 64)).astype(np.uint8), mode="L")

    def test_none_returns_same(self):
        self.assertIs(equalize_histogram(self.low, "none"), self.low)

    def test_global_spreads_to_full_range(self):
        out = np.asarray(equalize_histogram(self.low, "global"))
        self.assertEqual((out.min(), out.max()), (0, 255))
        self.assertGreater(out.std(), np.asarray(self.low).std())

    def test_global_keeps_order_and_original(self):
        before = np.asarray(self.low).copy()
        out = np.asarray(equalize_histogram(self.low, "global"))
        order = np.argsort(before.ravel(), kind="stable")
        self.assertTrue(np.all(np.diff(out.ravel()[order].astype(int)) >= 0))  # 밝기 순서 유지 (단조 변환)
        np.testing.assert_array_equal(np.asarray(self.low), before)  # 원본은 그대로

    def test_constant_image(self):
        flat = Image.fromarray(np.full((10, 10), 77, np.uint8), mode="L")
        np.testing.assert_array_equal(np.asarray(equalize_histogram(flat, "global")), 77)

    def test_clahe_raises_contrast_and_clip_matters(self):
        # 완만한 저대비 영상 (실제 흉부 영상처럼 밝기가 천천히 변함)
        yy, xx = np.mgrid[0:128, 0:128]
        smooth = Image.fromarray((100 + 20 * np.sin(xx / 9) + 15 * np.cos(yy / 13)).astype(np.uint8), mode="L")
        weak = np.asarray(equalize_histogram(smooth, "clahe", clip_limit=0.005))
        strong = np.asarray(equalize_histogram(smooth, "clahe", clip_limit=0.1))
        self.assertGreater(weak.std(), np.asarray(smooth).std())   # 원본보다 대비가 커진다
        self.assertFalse(np.array_equal(weak, strong))             # clip limit이 결과를 바꾼다
        self.assertEqual(strong.shape, (128, 128))

    def test_invalid_settings(self):
        with self.assertRaises(ValueError):
            equalize_histogram(self.low, "clahe", clip_limit=0)
        with self.assertRaises(ValueError):
            equalize_histogram(self.low, "unknown")


class TestMeasureCTR(unittest.TestCase):
    def _masks(self):
        lung = np.zeros((100, 200), bool)
        lung[20:80, 20:90] = True     # 왼쪽 폐
        lung[20:80, 110:180] = True   # 오른쪽 폐 → 가장 넓은 행 폭: 20~179 = 160px
        heart = np.zeros((100, 200), bool)
        heart[50:90, 60:140] = True   # 심장 60~139 = 80px
        return lung, heart

    def test_ratio_and_lines(self):
        ctr = measure_ctr(*self._masks())
        self.assertEqual((ctr["heart_width"], ctr["thorax_width"], ctr["ctr"]), (80, 160, 0.5))
        self.assertEqual(ctr["heart_line"], [60, 69, 139, 69])
        self.assertEqual(ctr["thorax_line"][0::2], [20, 179])

    def test_widest_row_is_used(self):
        lung, heart = self._masks()
        lung[40, 5:195] = True  # 한 행만 더 넓다
        self.assertEqual(measure_ctr(lung, heart)["thorax_width"], 190)

    def test_unmeasurable(self):
        lung, heart = self._masks()
        self.assertIsNone(measure_ctr(lung, np.zeros_like(heart)))
        self.assertIsNone(measure_ctr(np.zeros_like(lung), heart))
        one_lung = lung.copy()
        one_lung[:, 100:] = False  # 한쪽 폐만 잡히면 흉곽이 심장을 감싸지 못함
        self.assertIsNone(measure_ctr(one_lung, heart))


if __name__ == "__main__":
    unittest.main()
