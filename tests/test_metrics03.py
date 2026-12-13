"""Compare the Pilot 03 sweep with direct score filtering and greedy matching."""
import unittest

import numpy as np

from vv import metrics03 as audit
from vv.compare import assignments
from vv.dynamic import supported


class SweepTests(unittest.TestCase):
    def test_all_thresholds_against_direct_matching(self):
        # A tie in IoU goes to the first unused annotation. Removing a high-score
        # row can change the assignments of surviving lower-score rows.
        boxes = [[0, 0, 10, 10], [4, 0, 10, 10], [80, 80, 20, 20], [50, 50, 12, 12]]
        pred = np.array([[2, 0, 12, 10, .90], [0, 0, 10, 10, .90],
                         [80, 80, 100, 100, .5025], [0, 0, 10, 10, .30],
                         [5, 0, 15, 10, .27], [50, 50, 56, 62, .25],
                         [81, 80, 100, 99, .15], [2, 30, 8, 39, .03]])
        pred[:, 4] = pred[:, 4].astype("f")  # float32 detector scores in float64 rows
        heat = np.zeros((50, 50), np.float32)
        heat[1, 1], heat[45, 46], heat[28, 26] = .11, .05, .06
        for ratio, gate in [(1., None), (.6, .05), (.3, .10)]:
            mask = None if gate is None else audit.peaks(pred, heat, 100, 100) >= gate
            actual = audit.sweep(pred, audit.xyxy(boxes), mask, ratio=ratio)
            expected = []
            for t in audit.THRESHOLDS:
                # RF-DETR applies its strict floor to float32 scores first.
                selected = pred[pred[:, 4].astype("f") > np.float32(t * ratio)]
                if gate is not None:
                    selected = supported(selected, heat, 100, 100, float(t), gate)
                tp = int((assignments(selected, boxes) >= 0).sum())
                expected.append([tp, len(selected)-tp, len(boxes)-tp])
            with self.subTest(ratio=ratio):
                np.testing.assert_array_equal(actual, expected)

    def test_strict_floor_support_and_no_wrap_at_edge(self):
        pred = np.array([[0, 0, 2, 2, .25], [0, 0, 2, 2, np.float32(.15)],
                         [98, 98, 100, 100, .22]])
        heat = np.zeros((10, 10))
        heat[0, 1] = .05
        peak = audit.peaks(pred, heat, 100, 100)
        np.testing.assert_array_equal(peak, [.05, .05, 0.])
        keep = audit.accept(pred[:, 4], peak >= .05, np.array([.25]))
        np.testing.assert_array_equal(keep[:, 0], [True, False, False])
        self.assertFalse(audit.accept(pred[:, 4], None, np.array([.25])).any())

    def test_empty_cases(self):
        empty = np.empty((0, 5))
        one = np.array([[1., 1., 2., 2., .9]])
        for preds, boxes, expected in [(empty, [], [0, 0, 0]), (one, [], [0, 1, 0]),
                                       (empty, [[1, 1, 2, 2]], [0, 0, 1])]:
            source = dict(id=1, width=20, height=20, boxes=boxes)
            view = (20, [(0, 0)])
            for method in ("grid", "dynamic"):
                counts, result, ledger = audit.audit(method, source, {"v2": np.zeros((4, 4))},
                                                       view, preds, (preds, preds), 100)
                np.testing.assert_array_equal(counts[100], expected)
                self.assertEqual(len(result["misses"]), len(ledger))
                self.assertEqual(len(ledger), expected[-1])
        self.assertEqual(audit.metrics([0, 0, 0]), dict(tp=0, fp=0, fn=0, precision=0, recall=0))

    def test_calibration_ties_and_unattainable_target(self):
        # Most TP among feasible points, then fewest FP, then lowest threshold.
        pooled = np.array([[11, 3, 0], [10, 2, 1], [10, 1, 1], [10, 1, 1],
                           [9, 0, 2], [0, 0, 11]])
        self.assertEqual(audit.calibrate(pooled, .8), 2)
        self.assertEqual(audit.calibrate(pooled, 1.), 4)
        self.assertEqual(audit.calibrate(np.array([[4, 1, 0]]), .8), 0)
        for impossible in [pooled[:4], pooled[-1:]]:
            with self.assertRaises(ValueError):
                audit.calibrate(impossible, 1.)


class MissTests(unittest.TestCase):
    def test_all_failure_stages_on_one_frame(self):
        origins = [(0, 0), (70, 0)]
        boxes = [[180, 10, 10, 10], [165, 20, 10, 10], [5, 15, 10, 10],
                 [10, 40, 10, 10], [30, 40, 10, 10], [90, 60, 10, 10],
                 [125, 70, 10, 10], [125, 20, 10, 10], [125, 20, 10, 10]]
        source = dict(id=1, width=200, height=100, boxes=boxes)
        raw = np.array([[89, 60, 115, 70, .97], [125, 20, 135, 30, .95],
                        [90, 60, 100, 70, .90], [35, 40, 45, 50, .85],
                        [33, 40, 43, 50, .76], [125, 70, 135, 80, .2],
                        [10, 40, 20, 50, np.float32(.15)]])
        stages = audit.stages(raw, origins, 100, 200, 100)
        args = ("dynamic", source, {"v2": np.zeros((10, 20))}, (100, origins), raw, stages)
        counts, result, ledger = audit.audit(*args, point=100)
        curve, no_result, no_ledger = audit.audit(*args)
        np.testing.assert_array_equal(curve, counts)
        self.assertIsNone(no_result)
        self.assertEqual(no_ledger, [])
        self.assertEqual(counts[100].tolist(), [1, 2, 8])
        self.assertEqual(set(result["misses"].values()), set(audit.REASONS))
        self.assertEqual([r["gt_index"] for r in ledger], [0, 1, 2, 3, 4, 5, 6, 8])
        self.assertEqual([r["detail"] for r in ledger],
                         ["no_intersection", "partial", "no_raw_iou50", "below_floor",
                          "nms", "seam", "support", "one_to_one"])
        self.assertEqual(ledger[1]["visible"], .5)
        self.assertFalse(ledger[3]["above_floor"])
        self.assertFalse(ledger[4]["after_nms"])
        self.assertFalse(ledger[5]["after_seam"])
        self.assertFalse(ledger[6]["after_support"])
        self.assertTrue(ledger[7]["after_support"])


if __name__ == "__main__":
    unittest.main()
