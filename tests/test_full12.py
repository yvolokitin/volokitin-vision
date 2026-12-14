"""Known-answer checks for the full-frame phase diagnostic."""
from dataclasses import replace
from types import SimpleNamespace
import unittest

import numpy as np

from benchmarks import full12 as exp
from volokitin_vision.detectors import Detection


class FullPhaseTests(unittest.TestCase):
    def test_integer_translations_and_inverse_boxes(self):
        image = np.arange(11*13*3, dtype=np.uint16).reshape(11, 13, 3)
        original = Detection(1, "person", .7, (3., 2., 8., 9.), 0, (0, 0, 13, 11))
        for x in range(-2, 4):
            for y in range(-2, 4):
                expected = np.full_like(image, 128)
                for j, i in np.ndindex(image.shape[:2]):
                    if 0 <= i+x < 13 and 0 <= j+y < 11:
                        expected[j+y, i+x] = image[j, i]
                np.testing.assert_array_equal(exp.translate(image, x, y), expected)
                shifted = replace(original, xyxy=(3.+x, 2.+y, 8.+x, 9.+y))
                self.assertEqual(exp.back([shifted], x, y, 13, 11), [original])

    def test_padding_clips_and_discards_without_refilling(self):
        empty = Detection(1, "person", .95, (0., 0., 1., 1.), 2, (0, 0, 13, 11))
        kept = replace(empty, xyxy=(0., 0., 2.5, 2.5))
        self.assertEqual(exp.back([empty, kept], 1, 1, 13, 11), [replace(kept, xyxy=(0., 0., 1.5, 1.5))])
        edge = replace(empty, xyxy=(10., 8., 12., 10.))
        self.assertEqual(exp.back([edge], -2, -2, 13, 11), [replace(edge, xyxy=(12., 10., 13., 11.))])

    def test_opposite_shift_avoids_cropping_with_same_residue(self):
        frame = SimpleNamespace(width=3840, height=2160, boxes=[(1, (3800., 2100., 3838.66, 2157.79))])
        self.assertEqual(exp.shift(frame, 2, 2), (-2, 2))
        self.assertEqual(exp.shift(frame, 3, 3), (-1, -1))
        for dx, dy in exp.PHASES:
            x, y = exp.shift(frame, dx, dy)
            self.assertEqual((x % 4, y % 4), (dx, dy))
        with self.assertRaises(ValueError):
            exp.shift(frame, 4, 0)
        frame.boxes.append((1, (0., 0., 12., 12.)))
        with self.assertRaisesRegex(ValueError, "crop"):
            exp.shift(frame, 2, 0)

    def test_pairing_uses_ids_and_checks_all_phases(self):
        rows = [dict(frame=f, annotation=9, dx=x, dy=y, height=7., group="a",
                     hit500=int(x == 1 or f == 3), fixed=int(x == 1 and y == 1))
                for f in (2, 3) for x, y in exp.PHASES]
        counts = exp.stability(rows)
        self.assertEqual([(r["hit500"], r["fixed"]) for r in counts], [(4, 1), (16, 1)])
        for bad in (rows[:-1], rows+[rows[-1]], rows[:-1]+[dict(rows[-1], height=8.)]):
            with self.assertRaises(ValueError):
                exp.stability(bad)
