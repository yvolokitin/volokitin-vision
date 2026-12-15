"""Dev-only coverage accounting with known synthetic geometry."""

import unittest
from importlib.util import find_spec

import numpy as np

from benchmarks import field_decoder_coverage as coverage


def gt(key, area, *, crowd=False):
    return {
        "id": key,
        "area": area,
        "category_id": 90,
        "iscrowd": int(crowd),
        "bbox": [20, 10, 10, 10],
    }


def proposals(*entries):
    return np.asarray(
        [[20, 10, 20 + w, 20, c, 0.5] for w, c in entries], np.float32
    ).reshape(-1, 6)


@unittest.skipUnless(find_spec("pycocotools"), "Requires pycocotools")
class Coverage(unittest.TestCase):
    def setUp(self):
        self.boxes = dict.fromkeys(coverage.STAGES, proposals((10, 0), (5, 79)))

    def test_inclusive_iou_sparse_category_and_crowd(self):
        anns = [gt(1, 100), gt(2, 1200), gt(3, 12000), gt(4, 200, crowd=True)]
        rows = coverage.observations(12, anns, self.boxes)
        self.assertEqual([r["group"] for r in rows], ["small", "medium", "large"])
        self.assertEqual(rows[0]["raw800"], 0.5)
        self.assertEqual(rows[0]["raw800_any"], 1)
        result = coverage.summarize(rows)
        for row in result:
            self.assertEqual(row["gt"], 3 if row["group"] == "all" else 1)
            self.assertEqual(row["missed_any"], 0)
            self.assertEqual(row["missed"], row["gt"] if row["iou"] == 0.75 else 0)
            self.assertEqual(row["class_only"], row["missed"])

    def test_loss_then_geometry_recovery(self):
        for key in coverage.STAGES[1:-1]:
            self.boxes[key] = proposals()
        self.boxes["edge100"] = proposals((8, 79))
        rows = coverage.observations(12, [gt(1, 100)], self.boxes)
        result = coverage.summarize(rows)
        counts = {
            r["stage"]: r for r in result if r["group"] == "small" and r["iou"] == 0.50
        }
        self.assertEqual(counts["nms"]["lost"], 1)
        self.assertEqual(counts["nms"]["lost_any"], 1)
        self.assertEqual(counts["vote500"]["recovered"], 0)
        self.assertEqual(counts["edge100"]["recovered"], 1)
        self.assertEqual(counts["edge100"]["missed"], 0)

    def test_cannot_recover_on_filtering_or_accept_bad_class(self):
        self.boxes["raw800"] = proposals()
        rows = coverage.observations(12, [gt(1, 100)], self.boxes)
        with self.assertRaisesRegex(ValueError, "Pure filtering"):
            coverage.summarize(rows)
        self.boxes["raw800"] = proposals((10, 80))
        with self.assertRaisesRegex(ValueError, "Invalid proposal"):
            coverage.observations(12, [gt(1, 100)], self.boxes)

    @unittest.skipUnless(
        find_spec("torch") and find_spec("torchvision"), "Requires Field"
    )
    def test_project_before_suppression_and_separate_categories(self):
        raw = np.array(
            [
                [0, 0, 20, 20, 0, 0.8, 1, 0.8],
                [0, 0, 20, 20, 0, 0.7, 1, 0.7],
                [0, 0, 20, 20, 79, 0.6, 1, 0.6],
                [0, 0, 20, 20, 1, 0.2, 1, -1],
            ],
            dtype=np.float32,
        )
        expected = np.array(
            [[0, 0, 10, 10, 0, 0.8], [0, 0, 10, 10, 79, 0.6]], dtype=np.float32
        )
        recipe = {"quality": 1.0, "iou": 0.52, "power": 3.0, "vote": 0}
        stages = coverage._intermediates(raw, (40, 20), (80, 40), recipe, expected)
        self.assertEqual([len(s) for s in stages], [3, 2, 2, 2, 2])
        np.testing.assert_array_equal(stages[0][0, :4], expected[0, :4])
        np.testing.assert_array_equal(stages[1], expected)
