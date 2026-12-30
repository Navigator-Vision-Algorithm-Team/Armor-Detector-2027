import json
import unittest

import numpy as np

from armor import make_detector
from tools.stress import synthetic


class DetectionTests(unittest.TestCase):
    def test_blank(self):
        for mode in ("edge", "classical"):
            for level in [0, 128, 255]:
                x = np.full((720, 1280, 3), level, np.uint8)
                self.assertEqual(make_detector(mode)(x), [])

    def test_shape(self):
        detector = make_detector("edge")
        with self.assertRaises(ValueError):
            detector(np.zeros((720, 1280), np.uint8))
        with self.assertRaises(ValueError):
            detector(np.zeros((720, 1280, 3), np.float32))
        with self.assertRaises(ValueError):
            make_detector("bad")

    def test_scale_and_order(self):
        detector = make_detector("edge", adaptive=True)
        for k, label in enumerate(("1", "3", "4", "7", "base", "outpost"), 1):
            for t in (-1, 1):
                for scale in (0.60, 1.0):
                    with self.subTest(label=label, team=t, scale=scale):
                        im, q, _, _ = synthetic(scale, k, t, 53)
                        objs = detector(im)
                        match = [
                            r
                            for r in objs
                            if r.team == ("red" if t == 1 else "blue") and r.label == label
                        ]
                        self.assertTrue(match)
                        self.assertLess(np.linalg.norm(match[0].corners - q, axis=1).max(), 3.0)
                        self.assertEqual(
                            len(json.loads(json.dumps(match[0].to_dict()))["corners"]), 4
                        )

    def test_real_crops(self):
        import cv2

        from tools.data import ROOT

        if not (ROOT / "11_069.png").exists():
            self.skipTest("Extract the RMU dataset first")
        im = cv2.imread(str(ROOT / "11_069.png"))
        for mode in ("edge", "classical"):
            found = make_detector(mode)(im)
            self.assertTrue(any(d.team == "red" and d.label == "3" for d in found))
            for d in found:
                self.assertTrue(np.isfinite(d.corners).all())
                self.assertTrue(cv2.contourArea(d.corners, oriented=True) > 0)


if __name__ == "__main__":
    unittest.main()
