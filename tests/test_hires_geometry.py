"""Model-free coverage, crop projection and class-aware merge checks."""

import math
import random
import unittest

from PIL import Image

from volokitin_vision.detectors import Category, Detection, Prediction
from volokitin_vision.tiling import GridPlanner, WholeImage, grid, iou, nms, project, whole

PERSON = Category(1, "person", 0)
BICYCLE = Category(2, "bicycle", 1)


class GeometryTests(unittest.TestCase):
    def test_exact_coverage_and_last_pixel(self):
        for width, height, count in (
            (3840, 2160, 15),
            (7680, 4320, 45),
            (2160, 3840, 15),
            (4320, 7680, 45),
            (1024, 1024, 1),
            (1025, 1025, 4),
            (2453, 61, 3),
            (17, 25, 1),
            (1, 1, 1),
        ):
            with self.subTest(size=(width, height)):
                windows = grid(width, height, 1024, 192)
                self.assertEqual(len(windows), count)
                self.assertEqual(len(set(windows)), count)
                self.assertEqual(windows[-1][2:], (width, height))

                # Pixel-exact coverage via one bit per source pixel.
                rows = [0] * height
                for x1, y1, x2, y2 in windows:
                    self.assertTrue(0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height)
                    self.assertEqual((x2 - x1, y2 - y1), (min(width, 1024), min(height, 1024)))
                    mask = ((1 << (x2 - x1)) - 1) << x1
                    for y in range(y1, y2):
                        rows[y] |= mask
                full = (1 << width) - 1
                self.assertTrue(all(row == full for row in rows))

                last = windows[-1]
                x, y = width - last[0] - 1, height - last[1] - 1
                pixel = Prediction(0, 0.9, (x, y, x + 1, y + 1))
                det = project(pixel, last, count - 1, PERSON)
                self.assertEqual(det.xyxy, (width - 1, height - 1, width, height))
                self.assertEqual((det.tile_id, det.window), (count - 1, last))

    def test_planners_and_alignment(self):
        image = Image.new("RGB", (37, 10))
        self.assertEqual(WholeImage()(image), [(0, 0, 37, 10)])
        self.assertEqual(GridPlanner(16, 4)(image), [(0, 0, 16, 10), (12, 0, 28, 10), (21, 0, 37, 10)])
        self.assertEqual(grid(32, 16, 16, 0), [(0, 0, 16, 16), (16, 0, 32, 16)])
        self.assertEqual(grid(1, 1, 1, 0), whole(1, 1))
        self.assertEqual(whole(7680, 4320), [(0, 0, 7680, 4320)])

    def test_invalid_configuration(self):
        for args in (
            (0, 1, 2, 1), (1, -1, 2, 1), (2, 2, 0, 0), (2, 2, 4, 4),
            (2, 2, 4, -1), (2, 2, 4, 0.1), (2, 2, False, 0), (1.5, 2, 4, 0),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                grid(*args)
        for threshold in (-0.1, 1.1, math.nan):
            with self.assertRaises(ValueError):
                nms([], threshold)

    def test_clip_before_merge_and_preserve_category_id(self):
        window = (7000, 4000, 7680, 4320)
        custom = Category(42, "road marker", 1)
        raw = Prediction(1, 0.6, (-3, 12.5, 41.25, 330))
        actual = project(raw, window, 8, custom)
        self.assertEqual(actual, Detection(42, "road marker", 0.6, (7000, 4012.5, 7041.25, 4320), 8, window))
        with self.assertRaises(ValueError):
            project(raw, window, 8, PERSON)

    def test_discard_degenerate_or_nonfinite_predictions(self):
        window = (10, 20, 50, 60)
        for box in (
            (1, 1, 1, 3), (3, 3, 1, 1), (-5, -3, 0, 0), (2, 40, 4, 45),
            (math.nan, 0, 2, 3), (0, 0, 2, math.inf),
        ):
            self.assertIsNone(project(Prediction(0, 0.5, box), window, 0, PERSON))
        for score in (-0.01, 1.01, math.nan, math.inf):
            self.assertIsNone(project(Prediction(0, score, (1, 2, 3, 4)), window, 0, PERSON))

    def test_one_seam_duplicate_neighbor_and_overlapping_bicycle(self):
        left, right = grid(1800, 900, 1000, 200)
        rider = project(Prediction(0, 0.85, (900, 100, 960, 270)), left, 0, PERSON)
        duplicate = project(Prediction(0, 0.85, (101, 100, 161, 270)), right, 1, PERSON)
        neighbor = project(Prediction(0, 0.81, (155, 102, 210, 265)), right, 1, PERSON)
        bicycle = project(Prediction(1, 0.9, (900, 100, 960, 270)), left, 0, BICYCLE)
        candidates = [duplicate, bicycle, rider, neighbor]
        expected = [bicycle, rider, neighbor]
        self.assertEqual(nms(candidates, 0.5), expected)
        self.assertEqual(nms(reversed(candidates), 0.5), expected)
        self.assertEqual(nms([], 0.5), [])

    def test_iou_boundaries_and_equal_scores(self):
        frame = (0, 0, 512, 512)
        a = Detection(42, "flag", 0.8, (120, 0, 136, 8), 3, frame)
        b = Detection(42, "flag", 0.8, (128, 0, 136, 8), 1, frame)
        c = Detection(42, "flag", 0.8, (120, 0, 136, 8), 2, frame)
        self.assertEqual(iou(a.xyxy, b.xyxy), 0.5)
        self.assertEqual(iou(a.xyxy, (136, 0, 140, 8)), 0)
        self.assertEqual(iou(a.xyxy, (130, 0, 130, 8)), 0)
        self.assertEqual(nms([a, b, c], 0.5), [c, b])
        self.assertEqual(nms([b, a, c], 0.49), [c])

    def test_spatial_index_matches_exhaustive_nms(self):
        random_source = random.Random(42)
        boxes = []
        for i in range(160):
            x, y = random_source.randrange(400), random_source.randrange(400)
            box = (x, y, x + random_source.random() * 110, y + random_source.random() * 110)
            label = random_source.choice([PERSON, BICYCLE])
            boxes.append(Detection(label.category_id, label.name, i / 160, box, 0, (0, 0, 512, 512)))
        for threshold in (0, 0.25, 0.5, 1):
            reference = []
            for box in reversed(boxes):
                if all(
                    box.category_id != prev.category_id or iou(box.xyxy, prev.xyxy) <= threshold
                    for prev in reference
                ):
                    reference.append(box)
            self.assertEqual(nms(boxes, threshold), reference)
