"""Controls for spatial sampling, draws, ranking and paired verification."""
from importlib.util import find_spec
from types import SimpleNamespace
import unittest

import numpy as np

from benchmarks import transfer19, vision17


class ProtocolTests(unittest.TestCase):
    def test_schedule_balances_complete_epochs(self):
        small = range(7)
        a = list(vision17.schedule(small, 17, 7, 8))
        b = list(vision17.schedule(small, 17, 7, 8))
        self.assertEqual(a, b)
        ids = [idx for group in a for idx, seed in group]
        self.assertEqual(sorted(ids[:7]), list(small))
        self.assertEqual(sorted(ids[7:]), list(small))
        for args in (([], 1, 2, 4), (small, 2, 0, 4), (small, 2, 2, 6)):
            with self.assertRaises(ValueError):
                list(vision17.schedule(*args))

    def test_nested_draw_has_distinct_positive_groups(self):
        frames = [SimpleNamespace(image_id=i, groups=(("group_id", i//5),), boxes=(1,) if i % 4 else ())
                  for i in range(58)]
        for seed in transfer19.SEEDS:
            full = transfer19.draw(frames, seed, 50)
            self.assertEqual(len(set(f.image_id for f in full)), 50)
            self.assertNotEqual(full[0].groups, full[1].groups)
            self.assertTrue(all(f.boxes for f in full[:2]))
            for count in (2, 10):
                self.assertEqual(transfer19.draw(frames, seed, count), full[:count])
        with self.assertRaises(ValueError):
            transfer19.draw(frames[:5], 17, 2)


@unittest.skipUnless(find_spec("torch"), "Requires the detail extra")
class RouteTests(unittest.TestCase):
    def test_sparse_route_keeps_absolute_ids_and_padding(self):
        from benchmarks import route16 as r
        rgb = np.zeros((387, 1537, 3), dtype=np.uint8)
        f = r.features(rgb)
        self.assertEqual(f.shape, (10, 13))
        params = dict(mean=np.zeros(13), std=np.ones(13), weights=np.zeros(13))
        self.assertEqual(r.select(rgb, "content", params), [0, 1, 2])
        self.assertEqual(r.select(rgb, "uniform", params), [1, 5, 8])
        self.assertEqual(r.select(rgb, "full", params), list(range(10)))
        with self.assertRaises(ValueError):
            r.select(rgb, "unknown", params)
        [(idx, region, last)] = list(r.windows(rgb, [9]))
        self.assertEqual((idx, region), (9, (1536, 384, 1537, 387)))
        self.assertEqual(last.shape, (448, 448, 3))
        self.assertEqual(last[32, 32, 0], 0)
        self.assertEqual(last[32, 33, 0], 128)
        frame = SimpleNamespace(width=1537, height=387, boxes=[(1, (1535, 384, 1537, 386)),
                                                              (1, (0, 0, 32, 32))])
        self.assertEqual(r.labels(frame).tolist(), [0]*9+[1])

    def test_empty_signal_cannot_pass_even_if_faster(self):
        from benchmarks import route16 as r
        m = dict(ap_small=0., matched=dict(small_tp=0))
        groups = dict.fromkeys(("all", "uav-lakeside", "uav-residential"), m)
        report = dict(methods={k: dict(groups=groups, p95_ms=i) for i, k in enumerate(("content", "full"), 1)})
        self.assertFalse(r.decide(dict.fromkeys((42, 17, 91), report))["passed"])
        with self.assertRaises(ValueError):
            r.decide({42: report})

    def test_forged_training_record_and_mismatched_label_set(self):
        from benchmarks import audit20 as a
        draw = dict(image_ids=[10], source_sha256="hash")
        summary = dict(**draw, origin="scratch", seed=42, steps=1000, batch=6, batches_sha256="batch",
                       checkpoint_sha256="model", task="uav", frames=5, parent_sha256=None)
        fit = dict(**summary, mode="detail")
        a.verify_training(fit, summary, draw, None)
        for record in ({}, dict(summary, steps=2), dict(summary, parent_sha256="other")):
            with self.assertRaises(ValueError):
                a.verify_training(fit, record, draw, None)
        with self.assertRaises(ValueError):
            a.verify_training(fit, summary, dict(draw, source_sha256="other"), None)
