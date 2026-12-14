from importlib.util import find_spec
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image

from volokitin_vision.detectors import Prediction


@unittest.skipUnless(find_spec("torch") and find_spec("torchvision"), "Requires PyTorch and torchvision")
class AdditionalViews(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from benchmarks import budget27, votes22
        cls.g, cls.v = budget27, votes22

    def test_future_views_never_affect_priority(self):
        a = np.array([[0, 0, 2, 4, .5, 0, 0], [1, 2, 3, 5, .99, 0, 1]], float)
        b = a.copy()
        b[1] = (5, 5, 40, 40, .52, 0, 4)
        self.assertEqual(self.g.priority(a), self.g.priority(b))
        c = b.copy()
        c[0, 2:4] = 50
        self.assertGreater(self.g.priority(a), self.g.priority(c))
        probes = [c, a, b, b, a]
        self.assertEqual(self.g.choose(probes, 4, "priority"), [1, 2])
        self.assertEqual(self.g.choose(probes, 4, "uniform"), [1, 3])

    def test_online_request_count(self):
        model = self.v.VoteNet(True).eval()
        calls = []

        def predict(images, score, *, input_size):
            calls.append(len(images))
            self.assertEqual((score, input_size), (0., 640))
            return [[Prediction(1, .6, (3, 4, 14, 15))] for im in images]
        image = Image.new("RGB", (3840, 2160))
        adapter = SimpleNamespace(predict_batch=predict)
        dets, chosen, count = self.g.online(image, adapter, model, 4)
        self.assertEqual((calls, chosen, count), ([4, 4, 4, 3]+[4]*4, [0, 1, 2, 3], 31))
        self.assertGreater(len(dets), 15)
        self.assertTrue(all(d.xyxy[2] <= image.width and d.xyxy[3] <= image.height for d in dets))

    def test_gate_requires_nonzero_hits_and_every_domain(self):
        rows = [dict(method=k, domain=d, ap=30., ap_small=19. if k.startswith("uniform") else 20., budget=0)
                for k in ("full", "uniform-2", "priority-2", "uniform-4", "priority-4")
                for d in self.g.baselines18.COHORTS]
        self.assertFalse(any(r["passed"] for r in self.g.decision(rows)))
        for r in rows:
            r["budget"] = 20
        self.assertTrue(all(r["passed"] for r in self.g.decision(rows)))
        rows[-1]["ap"] = 15.
        self.assertEqual([r["passed"] for r in self.g.decision(rows)], [False, True])

    def test_seed_and_checkpoint_must_match(self):
        from unittest.mock import patch
        with patch.object(self.g.vote_adapter, "load_head", return_value=(None, {"seed": 17})):
            with self.assertRaisesRegex(ValueError, "seed"):
                self.g.audit(None, None, None, None, None)

    def test_repeat_order_and_nearest_rank(self):
        from collections import Counter
        import random
        from benchmarks import limits28 as b
        jobs = list(b.schedule(range(7), random.Random(b.SEED)))
        self.assertEqual(len(jobs), 21)
        self.assertEqual(Counter((r, i) for r, i, _ in jobs),
                         Counter((r, i) for r in range(3) for i in range(7)))
        self.assertTrue(all(sorted(order) == sorted(b.METHODS) for _, _, order in jobs))
        self.assertEqual(b.distribution(range(20, 0, -1)), dict(mean=10.5, p50=10.5, p95=19, n=20))
        self.assertEqual(b.distribution(range(12))["p95"], 11)

    def test_gate_requires_both_controls_and_speed(self):
        from benchmarks import limits28 as b
        quality = {k: dict(ap=20., ap_small=22., matched=dict(small_tp=7)) for k in b.METHODS}
        times = {k: dict(p95=500.) for k in b.METHODS}
        quality["priority-4"]["ap_small"] = 23.
        self.assertTrue(b.gate(quality, times))
        quality["whole2048"]["ap_small"] = 23.
        self.assertFalse(b.gate(quality, times))
        quality["whole2048"]["ap_small"] = 19.
        times["priority-4"]["p95"] = 501.
        self.assertFalse(b.gate(quality, times))

    def test_paired_diagnostics_preserve_frame_identity(self):
        from benchmarks.paired28 import compare
        frame = SimpleNamespace(width=200, height=100, annotation_ids=[3, 5], image_id=1,
                                boxes=[(1, (0, 20, 10, 30)), (1, (30, 20, 70, 60))])
        old = {1: dict(gt=[(3, 100, 10), (5, 1600, 40)], hits=[(3, .25), (5, .61)], fp=[.4])}
        new = {1: dict(hits=[(3, .29)], fp=[.2])}
        r = compare([frame], old, new, (.25, .25))
        self.assertEqual((r["gained"], r["lost"], r["kept"], r["missed_both"]), (1, 1, 0, 0))
        self.assertEqual((r["small_gained"], r["small_lost"], r["edge_missed_before"]), (1, 0, 1))
        self.assertEqual((r["edge_missed_after"], r["fp_before"], r["fp_after"]), (0, 1, 0))

    def test_memory_requires_complete_backend_measurements(self):
        from benchmarks import limits28 as b
        rows = {k: [None, None] for k in b.METHODS}
        self.assertIsNone(b.memory_limit(rows)["grid1024"])
        rows["grid1024"] = [5, 10]
        with self.assertRaises(ValueError):
            b.memory_limit(rows)
        self.assertEqual(b.memory_limit({k: [9, 15, 11] for k in b.METHODS})["priority-4"], 15)
