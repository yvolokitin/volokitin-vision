import importlib.util
import unittest
from unittest.mock import patch

from benchmarks import rtx09


class RecountTests(unittest.TestCase):
    def setUp(self):
        self.labels = dict(images=[dict(id=1), dict(id=2)], categories=[dict(id=1, name="person")],
                           annotations=[dict(id=1, image_id=1, category_id=1, bbox=[0, 0, 4, 8],
                                             iscrowd=0, area=32)])
        self.rows = [dict(image_id=1, detections=[
            dict(score=.8, xyxy=[0, 0, 4, 8], category_id=1, tile_id=0),
            dict(score=.7, xyxy=[0, 0, 4, 8], category_id=1, tile_id=0)]),
            dict(image_id=2, detections=[
                dict(score=.7, xyxy=[0, 0, 4, 8], category_id=1, tile_id=0),
                dict(score=.25, xyxy=[0, 0, 4, 8], category_id=1, tile_id=0)])]

    @patch.object(rtx09, "_ap", return_value={})
    def test_strict_budget_excludes_all_ties(self, _):
        result = rtx09.quality(self.labels, self.rows)
        self.assertEqual(result["fixed"]["fp"], 2)
        self.assertEqual(result["matched"]["score_exclusive"], .7)
        self.assertEqual(result["matched"]["fp"], 0)
        self.assertEqual(result["matched"]["small_tp"], 1)
        self.assertEqual(result["short_top500"], 1)
        self.assertEqual(result["short_fixed"], 1)

    def test_frames_and_gate(self):
        for rows, gate in [(self.rows[:1], False), (self.rows, True), (self.rows[:1]*2, False)]:
            with self.assertRaisesRegex(ValueError, "image ID"):
                rtx09.quality(self.labels, rows, gate)

    def test_one_to_one_and_boundaries(self):
        truth = [[0, 0, 32, 32]]
        hits, extra = rtx09._match(truth, [(.4, [0, 0, 32, 32], 0), (.6, [0, 0, 16, 32], 1)])
        self.assertEqual(hits, [(.6, truth[0])])
        self.assertEqual(extra, [.4])
        self.assertEqual(rtx09._counts(truth, hits, extra, .25)["small_tp"], 0)
        for bad in [[(float("nan"), [0, 0, 1, 1], 0)], [(.5, [0, 0, 1, 0], 0)],
                    [(.5, [0, 0, 1, 1], 0)]*501]:
            with self.assertRaises(ValueError):
                rtx09._match(truth, bad)

    def test_timing_counts_first_repeat_only(self):
        counts = dict(gt=1, tp=1, fp=0, fn=0, small_gt=1, small_tp=1)
        rows = [dict(repeat=i, latency_ms=i+1, gpu_peak_allocated_bytes=i+10) for i in range(20)]
        rows[0].update(image_id=1, detections_xyxy_score=[[0, 0, 4, 8, .9]], counts=counts, before_cap=1)
        info = dict(samples=20, latency_ms=dict(mean=10.5, p50=10.5, p95=19), fps=1000/10.5,
                    gpu_peak_allocated_bytes=29, fixed=counts)
        boxes = {1: [[0, 0, 4, 8]]}
        self.assertEqual(rtx09.timing(boxes, rows, info), {k: v for k, v in info.items() if k != "fps"})
        with self.assertRaisesRegex(ValueError, "fps"):
            rtx09.timing(boxes, rows, dict(info, fps=1))
        rows[0]["detections_xyxy_score"][0][2] = 1
        with self.assertRaisesRegex(ValueError, "frame counts"):
            rtx09.timing(boxes, rows, info)

    def test_require_complete_run(self):
        with patch.object(rtx09, "verify", return_value={"status": "PARTIAL"}):
            with self.assertRaisesRegex(ValueError, "complete handoff"):
                rtx09.recount(__file__, __file__)

    def test_failed_gate_and_unrelated_checkpoint(self):
        with self.assertRaisesRegex(ValueError, "gate"):
            rtx09._verify_quality({"fixed": {"tp": 0}}, {}, gate=True)
        with self.assertRaisesRegex(ValueError, "weights_sha256"):
            rtx09._verify_rf({"weights_sha256": "a"*64}, {"weights_sha256": "b"*64})

    @unittest.skipUnless(importlib.util.find_spec("pycocotools"), "requires pycocotools")
    def test_ap_and_tampered_summary(self):
        metrics = rtx09.quality(self.labels, self.rows)
        self.assertAlmostEqual(metrics["ap_small"], 1.)
        with self.assertRaisesRegex(ValueError, "ap_small"):
            rtx09._verify_quality(metrics, dict(metrics, ap_small=.5))
        self.rows[0]["detections"] = []
        self.assertEqual(rtx09.quality(self.labels, self.rows[:1], gate=True)["ap"], 0.)
        self.labels["annotations"][0].update(area=1024, bbox=[0, 0, 32, 32])
        self.assertIsNone(rtx09.quality(self.labels, self.rows[:1], gate=True)["ap_small"])
