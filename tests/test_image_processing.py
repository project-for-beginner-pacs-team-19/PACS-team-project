import unittest
import numpy as np
from PIL import Image

from service_modules.image_processing import (
    adjust_brightness_gamma,
    analyze_roi,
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

if __name__ == "__main__":
    unittest.main()