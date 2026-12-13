"""Model-independent known-answer checks for the matched horizontal controls."""
from types import SimpleNamespace
import unittest

import numpy as np

from benchmarks import geometry10 as geo


class GeometryTests(unittest.TestCase):
    def test_horizontal_controls_preserve_phase_at_both_borders(self):
        self.assertEqual(len(geo.SHIFTS), 33)
        self.assertEqual(geo.SHIFTS[0], 0)
        self.assertEqual(set(geo.SHIFTS[1:]), {s*d for d in range(120, 1801, 112) for s in (-1, 1)})
        for left in (0., .125, 1621.37, 3827.5):
            right = left+12.5
            values = geo.offsets((left, 1., right, 2.), 3840)
            self.assertEqual(values[0], 0)
            self.assertEqual(len(set(values)), 33)
            for dx in values:
                self.assertEqual(dx % 4, 0)
                self.assertGreaterEqual(left+dx, 0)
                self.assertLessEqual(right+dx, 3840)
                self.assertAlmostEqual((left+dx) % 4, left % 4)
                self.assertAlmostEqual(right+dx-(left+dx), 12.5)
        with self.assertRaises(ValueError):
            geo.offsets((0, 0, 12, 12), 12)

    def test_inclusive_iou_and_empty_or_invalid_boxes(self):
        box = (0, 0, 8, 8)
        self.assertEqual(geo.covered(box, np.array([[0, 0, 4, 8]])), 1)
        self.assertEqual(geo.covered(box, np.array([[0, 0, 3.99, 8]])), 0)
        self.assertEqual(geo.covered(box, np.array([[8, 8, 0, 0]])), 0)
        self.assertEqual(geo.covered(box, np.empty((0, 4))), 0)

    def test_dense_reach_window_agrees_with_exhaustive_search(self):
        rng = np.random.default_rng(42)
        cols, rows = 107, 39
        y, x = np.indices((rows, cols))
        maximum = np.array([43., 71.])
        centers = (np.stack((x, y), -1)+.5)*4+rng.uniform(-6, 6, (rows, cols, 2))
        sizes = rng.uniform(1, maximum, centers.shape)
        grid = geo.clipped(centers, sizes, (cols*4, rows*4))
        for _ in range(128):
            a = rng.uniform(0, (cols*4-12, rows*4-20))
            box = (*a, *(a+rng.uniform(1, (12, 20))))
            patch = geo.nearby(grid, box, 6+maximum/2)
            self.assertEqual(geo.covered(box, grid), geo.covered(box, patch))

    def test_independent_substitutions_distinguish_all_four_cases(self):
        box = (8, 8, 16, 16)
        for cx, width, reason in [(16., 8., "center_only"), (12., 3., "size_only"),
                                  (14.35, 6., "either"), (16., 3., "neither")]:
            grid = np.broadcast_to(np.array([cx, 12., width, 8.]), (6, 6, 4))
            original = geo.clipped(grid[..., :2], grid[..., 2:], (24, 24))
            self.assertEqual(geo.covered(box, original), 0)
            result = geo.diagnose(grid, box, (24, 24))
            self.assertEqual(result["repair"], reason)
            self.assertEqual(result["dx"], cx-12.)
            self.assertEqual(result["width_ratio"], width/8.)

    def test_diagnosis_neighborhood_does_not_wrap_or_cross_two_cells(self):
        grid = np.full((4, 4, 4), 16.)
        grid[2:, 2:] = [2, 2, 4, 4]
        box = (0, 0, 4, 4)
        self.assertEqual(geo.diagnose(grid, box, (16, 16))["repair"], "neither")
        grid[1, 1] = [2, 2, 1, 1]
        self.assertEqual(geo.diagnose(grid, box, (16, 16))["repair"], "size_only")

    def test_control_pipeline_rejects_non_nested_stages_and_changed_predictions(self):
        frame = SimpleNamespace(image_id=1, annotation_ids=[3], groups=[("group_id", "A")],
                                boxes=[(1, (8, 8, 16, 16))])
        pixels = np.zeros((24, 3840, 3), dtype=np.uint8)
        grid = np.full((6, 960, 4), 1.)
        inference = (grid, (7, 7), [np.array([[8, 8, 16, 16]])], [])
        with self.assertRaisesRegex(ValueError, "Coverage"):
            geo.measure(frame, pixels, inference, {"detections": []})
        with self.assertRaisesRegex(ValueError, "detections"):
            geo.measure(frame, pixels, inference, {"detections": [{}]})
