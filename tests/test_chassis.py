"""Scale-free kinematic checks for the offline four-panel visualizer."""

import importlib.util
import unittest

import numpy as np

from armor import Detection


@unittest.skipIf(importlib.util.find_spec("scipy") is None, "Install requirements-dev.txt")
class ChassisTest(unittest.TestCase):
    def setUp(self):
        from armor.chassis import Chassis, Geometry

        self.model = Chassis(Geometry(1120.0, 0.19))

    def sample(self, frame):
        state = np.array([620 + 0.42 * frame, 454.0, np.log(470), 0.18 + 0.025 * frame, 0.22, 0.0])
        pts = self.model.g.project(state)
        data = [
            Detection("red", "4", p, 1.0, (1.0, 1.0, 1.0, 1.0), "fixture")
            for i, p in enumerate(pts)
            if np.cos(state[3] + i * np.pi / 2) > 0.49
        ]
        return data, pts

    def test_rotation_and_forecast(self):
        errors = []
        for frame in range(160):
            det, _ = self.sample(frame)
            self.model.update(det, 1 / 60.0)
            self.assertIsNotNone(self.model.state)
            self.assertEqual(self.model.project().shape, (4, 4, 2))
            before = self.model.state.copy()
            ahead = self.model.project(0.1)
            np.testing.assert_array_equal(self.model.state, before)
            _, truth = self.sample(frame + 6)
            if frame > 30:
                errors.append(np.linalg.norm(ahead - truth, axis=-1).mean())
        self.assertLess(np.median(errors), 2.0)

    def test_coast_and_reacquire(self):
        self.model.update(self.sample(0)[0], 1 / 60.0)
        self.assertEqual(self.model.update([], 1 / 60.0), {})
        self.assertIsNotNone(self.model.project())
        for _ in range(12):
            self.model.update([], 1 / 60.0)
        self.assertIsNone(self.model.project())
        self.model.update(self.sample(1)[0], 1 / 60.0)
        self.assertEqual(self.model.key, ("red", "4"))

    def test_reject_bad_time_and_structures(self):
        with self.assertRaises(ValueError):
            self.model.update([], 0.0)
        item = self.sample(0)[0][0]
        item.label = "base"
        self.assertEqual(self.model.update([item], 1 / 60.0), {})
        self.assertIsNone(self.model.project())
