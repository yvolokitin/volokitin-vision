"""Verify parent-order COCO quality labels for the lightweight scoring head."""

import unittest
from importlib.util import find_spec

import numpy as np

from benchmarks.field51_targets import targets


def annotation(box, category=13, crowd=False):
    return {"category_id": category, "bbox": box, "iscrowd": int(crowd)}


class QualityTargetsTests(unittest.TestCase):
    def test_empty_and_background(self):
        boxes = np.empty((0, 6), np.float32)
        out = targets(boxes, [], (13,))
        self.assertEqual(out.shape, (0,))
        self.assertEqual(out.dtype, np.float32)
        np.testing.assert_array_equal(targets([[0, 0, 1, 1, 0, 1]], [], (13,)), [0])

    def test_match_once_per_threshold_and_class_in_parent_order(self):
        gt = [annotation([0, 0, 10, 10])]
        boxes = [
            [0, 0, 10, 10, 0, 1],
            [0, 0, 6, 10, 1, 0.8],
            [0, 0, 10, 10, 1, 0.8],
            [0, 0, 10, 10, 1, 0.7],
        ]
        np.testing.assert_allclose(targets(boxes, gt, (1, 13)), [0, 0.3, 0.7, 0])

    def test_last_gt_wins_tie(self):
        gt = [annotation([0, 0, 10, 10]), annotation([2, 0, 10, 10])]
        boxes = [[1, 0, 11, 10, 0, 1], [0, 0, 10, 10, 0, 0.8]]
        np.testing.assert_allclose(targets(boxes, gt, (13,)), [0.7, 1])

    def test_crowd_reusable_and_only_ignored_without_regular_match(self):
        boxes = [[0, 0, 10, 10, 0, 1]] * 3
        crowd = annotation([0, 0, 100, 100], crowd=True)
        np.testing.assert_array_equal(targets(boxes, [crowd], (13,)), [-1] * 3)
        gt = [crowd, annotation([0, 0, 6, 10])]
        np.testing.assert_array_equal(targets(boxes, gt, (13,)), [1, -1, -1])
        gt[0] = annotation([0, 0, 8, 100], crowd=True)
        # 3 TP, 4 ignored, 3 FP on the first detection.
        np.testing.assert_allclose(targets(boxes, gt, (13,)), [0.5, 0, 0])

    def test_invalid_inputs(self):
        for boxes in (
            [[0, 0, 1, 1, 0, 0.1], [0, 0, 1, 1, 0, 0.2]],
            [[0, 0, 0, 1, 0, 1]],
            [[0, 0, 1, 1, -1, 1]],
            [[0, 0, 1, 1, 0.1, 1]],
            [[0, 0, 1, 1, 1, 1]],
            [[0, 0, 1, 1, 0, np.nan]],
            [[0, 0, 1, 1, 0]],
        ):
            with self.assertRaises(ValueError):
                targets(boxes, [], (13,))

    @unittest.skipUnless(find_spec("pycocotools"), "Install pycocotools")
    def test_agrees_with_cocoeval_at_every_parent_detection(self):
        from pycocotools.cocoeval import COCOeval

        rng = np.random.default_rng(42)
        ids = (1, 13, 90)
        boxes = np.column_stack(
            (
                rng.integers(0, 6, (150, 2)),
                rng.integers(10, 16, (150, 2)),
                rng.integers(0, 3, 150),
                np.linspace(1, 0.01, 150),
            )
        )
        truth = []
        evaluator = COCOeval(iouType="bbox")
        evaluator.params.maxDets = [150]
        for i in range(18):
            cls = ids[i % len(ids)]
            box = rng.integers(0, 6, 2).tolist() + [10, 10]
            row = annotation(box, cls, i % 4 == 0)
            truth.append(row)
            evaluator._gts[1, cls].append(
                dict(row, id=i + 1, area=100, ignore=row["iscrowd"])
            )
        for i, (x, y, x2, y2, cls, score) in enumerate(boxes):
            w, h = x2 - x, y2 - y
            evaluator._dts[1, ids[int(cls)]].append(
                {"id": i + 1, "bbox": [x, y, w, h], "area": w * h, "score": score}
            )
        expected = np.full(len(boxes), np.nan)
        for cls in ids:
            evaluator.ious[1, cls] = evaluator.computeIoU(1, cls)
            row = evaluator.evaluateImg(1, cls, [0, 1e10], len(boxes))
            for j, index in enumerate(row["dtIds"]):
                hits = row["dtMatches"][:, j][~row["dtIgnore"][:, j]] > 0
                expected[index - 1] = hits.mean() if len(hits) else -1
        np.testing.assert_allclose(targets(boxes, truth, ids), expected)
