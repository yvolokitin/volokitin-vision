"""Synthetic candidate sets for COCO AP upper bounds."""

import unittest
from importlib.util import find_spec
from itertools import permutations, product
from types import SimpleNamespace

import numpy as np

from benchmarks import field51_bounds as audit


class MatchingTests(unittest.TestCase):
    def test_all_three_by_three_graphs_against_exhaustive_assignment(self):
        for bits in product((False, True), repeat=9):
            eligible = np.array(bits).reshape(3, 3)
            expected = max(
                sum(eligible[i, j] for i, j in enumerate(order))
                for order in permutations(range(3))
            )
            self.assertEqual(audit.cardinality(eligible), expected, bits)

    def test_rematching_and_partial_coverage_at_multiple_thresholds(self):
        # At 0.50 box 1 must take the first label so box 0 can take the second.
        overlap = np.array([[0.90, 0.50], [0.75, 0.01], [0.1, 0.2]])
        expected = [2] + [1] * 8 + [0]
        np.testing.assert_array_equal(audit.match_counts(overlap), expected)
        np.testing.assert_array_equal(audit.match_counts(overlap[:, ::-1]), expected)
        np.testing.assert_array_equal(audit.match_counts(overlap[:, :0]), 0)
        np.testing.assert_array_equal(audit.match_counts(overlap[:, :1]), [1] * 9 + [0])

    def test_precision_grid_class_weighting_and_empty_categories(self):
        # One match in three reaches 34 recall samples. No TP reaches none.
        counts = np.repeat(np.array([[1], [0], [0], [2]]), 10, axis=1)
        result = audit.summarize(counts, np.array([3, 1, 0, 2]))
        self.assertAlmostEqual(result["AP_upper"], 100 * (34 + 101) / (3 * 101))
        with self.assertRaises(ValueError):
            audit.summarize(np.zeros((1, 10), dtype=int), np.array([0]))


@unittest.skipUnless(find_spec("pycocotools"), "Requires pycocotools")
class BoxTests(unittest.TestCase):
    def test_relaxed_reuse_is_only_across_classes_in_the_same_image(self):
        first = {"image_id": 1, "category_id": 1, "iscrowd": 0, "bbox": [1, 1, 3, 3]}
        second = dict(first, category_id=6)
        crowd = dict(first, iscrowd=1, bbox=[30, 30, 3, 3])
        missing = dict(first, image_id=2)
        truth = {1: [first, first, second, crowd], 2: [missing]}
        gt = SimpleNamespace(
            anns=dict(enumerate(truth[1] + truth[2])),
            cats={1, 6},
            imgToAnns=truth,
        )
        result = audit.bounds(gt, [first, crowd])
        self.assertEqual(result["non_crowd_labels"], 4)
        fixed = result["fixed_classes"]
        relaxed = result["relaxed_cross_class_reuse"]
        self.assertEqual(fixed["max_tp_by_iou"], [1] * 10)
        self.assertEqual(relaxed["max_tp_by_iou"], [2] * 10)
        self.assertAlmostEqual(fixed["AP_upper"], 50 * 34 / 101)
        self.assertAlmostEqual(relaxed["AP_upper"], 50 * (34 + 101) / 101)


if __name__ == "__main__":
    unittest.main()
