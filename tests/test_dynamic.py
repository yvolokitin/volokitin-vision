"""Small deterministic tests without weights or hardware acceleration."""
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from vv import benchmark, infer, revisit
from vv.dynamic import Policy, choose_crops, plan, supported


class WindowTests(unittest.TestCase):
    def test_move_and_stop(self):
        heat = np.zeros((20, 40))
        policy = Policy(side=100, step=10, margin=10, min_windows=1, max_windows=4, min_gain=.5)
        heat[0, 0] = 1
        self.assertEqual(plan(heat, 400, 200, policy), [(0, 0)])
        heat[-1, -1] = 1
        self.assertEqual(set(plan(heat, 400, 200, policy)), {(0, 0), (300, 100)})
        heat[10, 22] = 1
        before = heat.copy()
        crops = plan(heat, 400, 200, policy)
        self.assertEqual(len(crops), 3)
        self.assertTrue(any(x + 10 <= 225 < x + 90 and y + 10 <= 105 < y + 90 for x, y in crops))
        np.testing.assert_array_equal(heat, before)

    def test_degenerate_and_dense_maps(self):
        self.assertEqual(plan(np.zeros((3, 5)), 100, 100), [(0, 0)])
        for peaks, expected in [(0, 4), (1, 8)]:
            heat = np.full((68, 120), peaks, np.float32)
            origins = plan(heat, 3840, 2160)
            self.assertEqual(origins, plan(heat, 3840, 2160))
            self.assertEqual(len(set(origins)), expected)
            self.assertTrue(all(0 <= x <= 3840 - 1088 and 0 <= y <= 2160 - 1088 for x, y in origins))

    def test_uncertain_frame_falls_back_to_full_coverage(self):
        heat = np.zeros((68, 120), np.float32)
        side, origins = choose_crops(heat, 3840, 2160)
        self.assertEqual(side, 1536)
        self.assertEqual(len(origins), 6)
        self.assertEqual(origins[-1], (3840 - side, 2160 - side))
        _, portrait = choose_crops(heat.T, 2160, 3840)
        self.assertEqual(set(portrait), {(y, x) for x, y in origins})
        self.assertEqual(choose_crops(heat, 3840, 2160, Policy(weak_mass=0))[0], 1088)
        heat[0, :12] = 1
        self.assertEqual(choose_crops(heat, 3840, 2160)[0], 1088)

    def test_bad_arguments(self):
        for h in [np.array([1]), np.zeros((0, 2)), [[-1]], [[np.inf]], [[np.nan]]]:
            with self.assertRaises(ValueError):
                plan(h, 100, 100)
            with self.assertRaises(ValueError):
                choose_crops(h, 3840, 2160)
        for kwargs in [dict(min_windows=9), dict(step=0), dict(side=128), dict(min_gain=np.nan)]:
            with self.assertRaises(ValueError):
                Policy(**kwargs)

    def test_revisit_needs_disagreement_and_skips_detected_cells(self):
        heat = np.ones((10, 10))
        preds = np.array([[0, 0, 10, 10, .9]])
        self.assertIsNone(revisit.residual(heat*.01, 100, 100, [(0, 0)], 100, preds))
        self.assertIsNone(revisit.residual(heat, 100, 100, [(0, 0)], 100, np.repeat(preds, 75, axis=0)))
        rem = revisit.residual(heat, 100, 100, [(0, 0)], 100, preds)
        self.assertEqual(rem.sum(), 96)
        self.assertEqual(heat.sum(), 100)

    def test_revisit_merges_scales_and_counts_extra_calls(self):
        image = Image.new("RGB", (3840, 2160))
        heat = np.ones((68, 120), np.float32)
        first = np.array([[10, 10, 40, 30, .65]])
        second = np.array([[10, 10, 40, 30, .9], [60, 10, 90, 30, .8]])
        with patch.object(infer, "heatmap", return_value=heat), \
                patch.object(infer, "predict", return_value=(first, 8)), \
                patch.object(revisit, "predict", return_value=(second, 2)):
            preds, _, _, calls, extra = infer.detect(None, image, "net", retry=True)
        self.assertEqual(calls, 12)
        self.assertEqual([s for x, y, s in extra], [640, 640, 1536, 1536])
        np.testing.assert_array_equal(preds, second)

    def test_support_around_centre(self):
        heat = np.zeros((10, 10))
        heat[0, 1] = .05
        preds = np.array([[60, 60, 80, 80, .3], [0, 0, 10, 10, .25],
                          [90, 90, 100, 100, .24], [5, 5, 15, 15, .16]])
        np.testing.assert_array_equal(supported(preds, heat, 100, 100, .25, .05), preds[[0, 1, 3]])
        self.assertEqual(supported(preds[:0], heat, 100, 100, .25, .05).shape, (0, 5))


class PairedTests(unittest.TestCase):
    def test_training_leakage(self):
        data = {"sources": [dict(id=i, scene=str(i), split="valid" if i == 300 else "train")
                            for i in [3, 300, 301]]}
        meta = dict(ids=[3], scenes=["3"])
        rows = benchmark.evaluation_frames(data, "pilot", meta)
        self.assertEqual([s["id"] for s in rows], [300, 301])
        self.assertEqual(benchmark.evaluation_frames(data, "holdout", meta), rows[:1])
        for bad in [dict(meta, ids=[301]), dict(meta, scenes=["300"])]:
            with self.assertRaises(ValueError):
                benchmark.evaluation_frames(data, "pilot", bad)

    def test_baseline_and_strict_path(self):
        im = Image.new("RGB", (3840, 2160))
        support = dict(floor=.15, min_heat=.05)
        empty = np.empty((0, 5))
        with patch.object(infer, "heatmap", return_value=np.ones((68, 120))) as heat, \
                patch.object(infer, "predict", return_value=(empty, 15)) as model:
            prediction = infer.detect(None, im, None, Policy(), support, grid=True)
            heat.assert_not_called()
            self.assertEqual(len(prediction[2]), 15)
            self.assertEqual(model.call_args.args[3], .25)
            infer.detect(None, im, "net", Policy(), support)
            self.assertEqual(model.call_args.args[3], .15)
            infer.detect(None, im, "net", Policy(), None)
            self.assertEqual(model.call_args.args[3], .25)
            self.assertEqual(heat.call_count, 2)
            result = infer.detect(None, im, "net", Policy(), support, grid=True)
            self.assertEqual(len(result[2]), 15)
            self.assertEqual(model.call_args.args[3], .15)
            self.assertEqual(heat.call_count, 3)

    def test_paired_timing_and_metrics(self):
        source = dict(id=1, file_name="00001.jpg", boxes=[[10, 10, 5, 5]])
        grid = (np.array([[10, 10, 15, 15, .7]]), 100, [(0, 0)], 1, [])
        dynamic = (np.array([[10, 10, 15, 15, .2]]), 100, [(0, 0)], 1, [])
        with patch.object(benchmark, "detect", side_effect=[grid, dynamic, dynamic, grid]) as call, \
                patch.object(benchmark, "perf_counter", side_effect=[0, 5, 6, 8, 10, 11, 12, 15]), \
                patch("vv.infer.heatmap") as sync:
            preds, times = benchmark.measure(None, None, "selector", None, None, 2, 0, sync)
            self.assertEqual([c.args[2] for c in call.call_args_list], [None, "selector", "selector", None])
            self.assertEqual(sync.call_count, 8)
        row = benchmark.evaluate(source, preds, times)
        result = benchmark.aggregate([row])
        self.assertEqual(result["speedup"], 4/1.5)
        self.assertEqual(result["recall_delta_pp"], 0)
        self.assertTrue(result["target_met"])
        self.assertEqual(result["summary"]["dynamic"]["strict"]["tp"], 0)
        self.assertEqual(result["summary"]["dynamic"]["covered"], 1)
