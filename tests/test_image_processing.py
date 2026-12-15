import unittest
import numpy as np
from PIL import Image

from service_modules.image_processing import (
    adjust_brightness_gamma,
    analyze_roi,
    apply_unsharp_mask,
    draw_roi_box,
)

class TestImageProcessing(unittest.TestCase):
    def setUp(self):
        arr = np.full((100, 100), 100, dtype=np.uint8)
        self.sample_img = Image.fromarray(arr, mode="L")

    def test_gamma_brighten_and_preserve_original(self):
        bright_img = adjust_brightness_gamma(self.sample_img, gamma=0.5)
        bright_val = np.array(bright_img)[0, 0]
        original_val = np.array(self.sample_img)[0, 0]

        self.assertGreater(bright_val, original_val)
        self.assertEqual(original_val, 100)

    def test_gamma_invalid_value(self):
        with self.assertRaises(ValueError):
            adjust_brightness_gamma(self.sample_img, gamma=0.0)

    def test_analyze_roi_valid(self):
        result = analyze_roi(self.sample_img, 10, 10, 60, 60)
        self.assertEqual(result["width"], 50)
        self.assertEqual(result["mean"], 100.0)
        self.assertEqual(len(result["histogram"]), 256)

    def test_analyze_roi_out_of_bounds(self):
        with self.assertRaises(ValueError):
            analyze_roi(self.sample_img, 10, 10, 150, 60)

    def test_apply_unsharp_mask_enhances_edge_contrast(self):
        arr = np.full((50, 50), 80, dtype=np.uint8)
        arr[:, 25:] = 180
        edge_img = Image.fromarray(arr, mode="L")

        result = apply_unsharp_mask(edge_img, radius=2.0, amount=1.5)
        res_arr = np.array(result)

        self.assertLess(int(res_arr[:, 24].mean()), 80)
        self.assertGreater(int(res_arr[:, 25].mean()), 180)
        self.assertEqual(int(res_arr[25, 0]), 80)
        self.assertEqual(int(res_arr[25, 49]), 180)

    def test_apply_unsharp_mask_zero_amount_preserves_image(self):
        result = apply_unsharp_mask(self.sample_img, radius=2.0, amount=0.0)
        self.assertEqual(result.mode, self.sample_img.mode)
        self.assertEqual(result.size, self.sample_img.size)
        self.assertTrue(np.array_equal(np.array(result), np.array(self.sample_img)))
        self.assertIsNot(result, self.sample_img)

    def test_apply_unsharp_mask_clipping_bounds(self):
        arr = np.full((50, 50), 10, dtype=np.uint8)
        arr[:, 25:] = 250
        high_contrast_img = Image.fromarray(arr, mode="L")

        result = apply_unsharp_mask(high_contrast_img, radius=2.0, amount=3.0)
        res_arr = np.array(result)

        self.assertEqual(res_arr.dtype, np.uint8)
        self.assertEqual(int(res_arr[:, 24].min()), 0)
        self.assertEqual(int(res_arr[:, 25].max()), 255)

    def test_apply_unsharp_mask_invalid_params(self):
        with self.assertRaises(ValueError):
            apply_unsharp_mask(self.sample_img, radius=0, amount=1.0)
        with self.assertRaises(ValueError):
            apply_unsharp_mask(self.sample_img, radius=-1.5, amount=1.0)
        with self.assertRaises(ValueError):
            apply_unsharp_mask(self.sample_img, radius=2.0, amount=-0.5)

if __name__ == "__main__":
    unittest.main()