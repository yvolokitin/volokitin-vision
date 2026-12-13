"""Small CPU-only fixtures. No images, benchmark records, production or model imports."""
from copy import deepcopy
import unittest

from tools import verify04b as v


class IndependentPilot04b(unittest.TestCase):
    def setUp(self):
        self.src = dict(width=3840, height=2160, id=1, group="A", boxes=[[1222, 50, 20, 20]])
        self.old = dict(series="edge", method="six_support", batch=8, id=1, group="A",
                        repeat=1, ms=10, tile=1408, origins=v.core.fixed_plan(3840, 2160, 1408),
                        windows=6, batches=[6], calls=1, tp=1, fp=1, fn=0,
                        detections=[[1218, 50, 1238, 70, .23, 0], [1226, 50, 1246, 70, .19, -1]])
        self.new = dict(self.old, method="six_support_edge", fp=0, detections=[[1226, 50, 1246, 70, .19, 0]])

    def test_inclusive_band_full_containment_and_external_edges(self):
        def remove(box, score=.25):
            return v.edge_excluded([*box, score], [(0, 0), (90, 50)], 100, 190, 150)
        for coords in ([20, 20, 96, 70], [20, 20, 60, 96], [94, 70, 120, 115], [110, 54, 140, 80]):
            self.assertTrue(remove(coords))
        self.assertFalse(remove([20, 20, 95.999999, 70]))
        self.assertFalse(remove([20, 20, 96, 70], .250001))
        self.assertFalse(remove([20, 20, 96, 70], .15))
        self.assertFalse(remove([0, 0, 70, 70]))
        self.assertFalse(remove([112, 80, 190, 150]))
        self.assertFalse(remove([2, 10, 102, 40]))  # Not contained in either window.
        self.assertFalse(remove([90, 30, 95, 70]))  # Merely crosses second window's top.

    def test_edge_must_keep_order_but_redo_gt(self):
        a = v.inspect_row(self.old, self.src)
        b = v.inspect_row(self.new, self.src)
        self.assertEqual(v.edge_test(a, b, self.src)["mismatched"], 0)
        impact = v.edge_impact(a, b)
        self.assertEqual((impact["removed_tp"], impact["fp_to_tp"], impact["rematched"]), (1, 1, 1))
        self.assertEqual(v.edge_impact(b, a)["not_subsequence"], 1)
        broken = deepcopy(self.new)
        broken["detections"][0][-1] = -1
        with self.assertRaisesRegex(ValueError, "GT match"):
            v.inspect_row(broken, self.src)
        with self.assertRaisesRegex(ValueError, "forbidden"):
            v.inspect_row(dict(self.old, method="six_support_edge"), self.src)

    def test_edge_over_removal_is_rejected(self):
        old = v.inspect_row(self.old, self.src)
        empty = dict(self.new, detections=[], tp=0, fp=0, fn=1)
        with self.assertRaisesRegex(ValueError, "non-eligible"):
            v.edge_test(old, v.inspect_row(empty, self.src), self.src)

    def test_schedule_and_repeat_order(self):
        modes = [("a", 8), ("b", 8), ("c", 8)]
        order = lambda j, r: sorted(modes, key=lambda mode: v.scheduled_position(modes, mode, j, r))
        self.assertEqual(order(0, 1), modes)
        self.assertEqual(order(0, 2), [modes[0], modes[2], modes[1]])
        self.assertEqual(order(3, 1), modes[::-1])
        self.assertEqual(order(2, 1), [modes[2], modes[0], modes[1]])
        key = ("edge", "six_support", 8)
        self.assertEqual(list(v.consistency_pairs({key})), [
            (key, key, 2, 1, "repeat"), (key, key, 3, 1, "repeat")])

    def test_batch_tail_b15_and_strict_threshold(self):
        with self.assertRaisesRegex(ValueError, "scores"):
            v.inspect_row(dict(self.old, method="six"), self.src)
        grid = dict(self.old, method="grid_support", windows=15, batches=[8, 7], calls=2,
                    origins=v.core.fixed_plan(3840, 2160, 1024), tile=1024)
        v.inspect_row(grid, self.src)
        v.inspect_row(dict(grid, batch=15, batches=[15], calls=1), self.src)
        for patch in (dict(batches=[8, 8]), dict(calls=1), dict(batch=15)):
            with self.assertRaises(ValueError):
                v.inspect_row(dict(grid, **patch), self.src)

    def test_micro_quality_loses_no_gt_to_repeated_measurements(self):
        sample = {(1, r): v.inspect_row(dict(self.old, repeat=r, ms=t), self.src)
                  for r, t in enumerate([3., 12., 3.], 1)}
        means = v.by_frame(sample)
        ref = {1: dict(means[1], mean_ms=12.)}
        result = v.summary(means, ref, [1])
        self.assertEqual((result["gt"], result["tp"], result["fp"]), (1, 1, 1))
        self.assertEqual((result["mean_ms"], result["speedup"], result["frames_2x"]), (6., 2., 1))
        self.assertTrue(result["meets_goal"])

    def test_validation_tie_and_split_controls(self):
        modes = v.SERIES["main"]
        sample = {(1, r): v.inspect_row(dict(self.old, repeat=r), self.src) for r in v.REPS}
        data = {("validation", m, b): sample for m, b in modes}
        lock = dict(validation_ids=[1], selected=dict.fromkeys(v.MAIN, 8),
                    mean_ms={m: {str(b): 10. for k, b in modes if k == m} for m in v.MAIN})
        self.assertEqual(v.validation_choice(lock, data, [1], modes)["grid"], 8)
        lock["selected"]["grid"] = 15
        with self.assertRaisesRegex(ValueError, "selection.json"):
            v.validation_choice(lock, data, [1], modes)
        groups = v.subsets({1: {"group": "A"}, 2: {"group": "B"}, 3: {"group": "A"}})
        self.assertEqual(groups["leave_one_out", "A"], {2})
        self.assertEqual(groups["group", "A"], {1, 3})

    def test_thread_mismatch_is_not_hidden_by_equal_counts(self):
        a = v.inspect_row(self.old, self.src)
        changed = deepcopy(self.old)
        changed["detections"][0][4] += .000001
        b = v.inspect_row(changed, self.src)
        data = {("thread", "six_support", 8): {(1, 1): a},
                ("thread", "six_support_thread", 8): {(1, 1): b}}
        self.assertEqual(v.thread_differences(data, "thread"), [["six_support_thread", 1, 1]])


if __name__ == "__main__":
    unittest.main()
