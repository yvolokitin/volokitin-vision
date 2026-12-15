"""Numerical checks for independent P2 supervision."""

import unittest

import numpy as np

from benchmarks.field_seed_targets import targets


def gt(box, category=90, crowd=False):
    return {"bbox": box, "category_id": category, "iscrowd": int(crowd)}


def proposal(x=0, y=0, r=100, b=100, cls=0, rank=0.1):
    return [x, y, r, b, cls, 0.8, 0.75, rank]


class SeedTargets(unittest.TestCase):
    def score(self, rows, boxes):
        return targets(
            np.asarray(rows, np.float32), boxes, [90, 1], (100, 100), (100, 100)
        )

    def test_duplicates_keep_best_regular_match_over_reusable_crowd(self):
        rows = [proposal(), proposal(), proposal(cls=1)]
        boxes = [
            gt([0, 0, 50, 100]),
            gt([0, 0, 75, 100]),
            gt([0, 0, 100, 100], crowd=True),
        ]
        y = self.score(rows, boxes)
        self.assertEqual(y.dtype, np.float32)
        np.testing.assert_array_equal(y, np.array([0.6, 0.6, 0], np.float32))
        np.testing.assert_array_equal(y, self.score(rows, boxes[::-1]))

    def test_crowd_uses_intersection_over_proposal(self):
        crowd = gt([0, 0, 50, 100], crowd=True)
        rows = [
            proposal(),
            proposal(5, 5, 10, 10),
            proposal(1, 0, 100, 100),
            proposal(cls=1),
        ]
        np.testing.assert_array_equal(self.score(rows, [crowd]), [-1, -1, 0, 0])

    def test_clip_padding_rounding_and_invalid_boxes(self):
        rows = np.array(
            [
                proposal(-5, 0, 320, 640),
                proposal(640, 0, 660, 10),
                proposal(1, 4, 0, 5),
                proposal(rank=-1),
                proposal(rank=0),
                proposal(x=np.nan),
                proposal(cls=0.5),
                proposal(0, 0, 640, 333),
            ],
            dtype=np.float32,
        )
        before = rows.copy()
        y = targets(rows, [gt([0, 0, 250, 260])], [90], (500, 260), (640, 333))
        np.testing.assert_array_equal(
            y, np.array([1, -1, -1, -1, -1, -1, -1, 0.1], np.float32)
        )
        np.testing.assert_array_equal(rows, before)
        np.testing.assert_array_equal(
            self.score([proposal(), proposal(rank=0)], []), [0, -1]
        )
        self.assertEqual(self.score(np.empty((0, 8)), []).shape, (0,))

    def test_all_ten_thresholds_and_malformed_inputs(self):
        for i, k in enumerate(range(50, 100, 5), 1):
            self.assertAlmostEqual(
                self.score([proposal()], [gt([0, 0, k, 100])])[0], i / 10
            )
        with self.assertRaises(ValueError):
            self.score([[0] * 7], [])
        with self.assertRaises(ValueError):
            self.score([proposal()], [gt([0, 0, -1, 3])])
        with self.assertRaises(ValueError):
            targets([proposal()], [], [1, 1], (640, 640), (640, 640))
        with self.assertRaises(ValueError):
            targets([proposal()], [], [1], (0, 640), (640, 640))

    def test_non_square_projection_against_per_box_reference(self):
        rng = np.random.default_rng(991)
        cats = [1, 13, 90]
        size = (503, 318)
        scaled = (640, 405)
        boxes = [
            gt([*rng.integers(30, 240, 2), 80, 60], cats[i % 3], i % 4 == 0)
            for i in range(16)
        ]
        raw = []
        expected = []
        for i in range(192):
            ann = boxes[i % len(boxes)]
            a, b, w, h = ann["bbox"]
            x, y, r, bottom = np.array([a, b, a + w, b + h]) + rng.normal(0, 9, 4)
            cls = cats.index(ann["category_id"])
            raw.append(
                proposal(
                    x * 640 / 503, y * 405 / 318, r * 640 / 503, bottom * 405 / 318, cls
                )
            )
            area = (r - x) * (bottom - y)
            ignored = False
            best = 0
            for other in boxes:
                if other["category_id"] != cats[cls]:
                    continue
                l, t, w, h = other["bbox"]
                width = max(0, min(r, l + w) - max(x, l))
                height = max(0, min(bottom, t + h) - max(y, t))
                overlap = width * height
                if other["iscrowd"]:
                    ignored |= overlap >= area / 2
                else:
                    best = max(best, overlap / (w * h + area - overlap))
            count = sum(best >= level / 100 for level in range(50, 100, 5))
            expected.append(-1 if not count and ignored else count / 10)
        np.testing.assert_array_equal(
            targets(raw, boxes, cats, size, scaled), np.asarray(expected, np.float32)
        )
