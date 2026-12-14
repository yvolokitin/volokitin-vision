"""Paired decoder semantics, boundaries and crowd accounting on synthetic data."""
from importlib.util import find_spec
import itertools
import math
import unittest

import numpy as np

from volokitin_vision.tiling import iou


@unittest.skipUnless(find_spec("torch"), "Install the detail extra")
class PeakTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from benchmarks import peaks23
        cls.torch, cls.p = torch, peaks23
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        cls.torch.set_num_threads(cls.threads)

    def test_stronger_neighbor_exception_all_directions(self):
        torch = self.torch
        for dy, dx in itertools.product((-1, 0, 1), repeat=2):
            if (dy, dx) == (0, 0):
                continue
            with self.subTest(dy=dy, dx=dx):
                logits = torch.zeros(1, 2, 3, 3)
                boxes = torch.full((1, 4, 3, 3), 2.)
                logits[0, 0, 1+dy, 1+dx] = 4.
                self.assertFalse(self.p.keep(logits, boxes)[0, 0, 1, 1])
                self.assertTrue(self.p.keep(logits, boxes)[0, 1, 1, 1])
                boxes[0, 0, 1, 1] += 2.
                self.assertTrue(self.p.keep(logits, boxes)[0, 0, 1, 1])
                boxes[0, 2:, 1, 1] = 32.
                boxes[0, 0, 1, 1] += 50.
                self.assertFalse(self.p.keep(logits, boxes)[0, 0, 1, 1])

    def test_against_scalar_geometry(self):
        rng = np.random.default_rng(42)
        shape = (2, 3, 9, 8)
        logits = rng.integers(0, 4, shape)
        xywh = rng.uniform(0.1, 40, (2, 4, 9, 8))
        actual = self.p.keep(self.torch.from_numpy(logits), self.torch.from_numpy(xywh)).numpy()

        def exempt(a, b):
            def box(x, y, w, h):
                return x-w/2, y-h/2, x+w/2, y+h/2
            return (a[2]*a[3] < 1024 and b[2]*b[3] < 1024 and math.dist(a[:2], b[:2]) >= 2
                    and iou(box(*a), box(*b)) <= .1)

        for n, c, y, x in np.ndindex(*shape):
            checks = [exempt(xywh[n, :, i, j], xywh[n, :, y, x])
                      for i in range(max(y-1, 0), min(y+2, shape[2]))
                      for j in range(max(x-1, 0), min(x+2, shape[3]))
                      if logits[n, c, i, j] > logits[n, c, y, x]]
            self.assertEqual(bool(actual[n, c, y, x]), all(checks))

    def test_close_distinct_labels_and_padded_neighbor(self):
        torch, net = self.torch, self.p.net
        side = net.CORE+net.HALO*2
        t = net.encode([(0, (84, 84, 86, 86)), (0, (88, 84, 90, 86))], [], side, 1, net.HALO)
        scores = torch.full((1, 1, side//4, side//4), -30.)
        scores[0, 0, 21, 21:24] = torch.tensor([8., 7., 30.])
        out = self.p.decode((scores, torch.from_numpy(t[1:5])[None]), [(52, 52)])
        counts = {k: int((v[:, :, 1] > .25).sum()) for k, v in out.items()}
        self.assertEqual(counts, {"peak": 1, "geometry": 2, "none": 2})
        for v in out.values():
            self.assertEqual(tuple(v.shape), (1, 100, 6))
            self.assertAlmostEqual(float(v[0, 0, 1]), .99966466, places=6)
        np.testing.assert_allclose(out["geometry"][0, :2, 2:].numpy(), [[45, 45, 2, 2], [49, 45, 2, 2]])
        self.assertTrue(torch.equal(out["geometry"], out["none"]))

    def test_exact_baseline_even_on_partial_blocks(self):
        spatial, v = self.p.spatial, self.p.vision17
        model = spatial.initialize(v.CATEGORIES, 42).eval()
        image = np.random.default_rng(42).integers(0, 256, (385, 391, 3), dtype=np.uint8)
        predicted = self.p.predict(model, image)
        self.assertEqual(predicted["peak"], v.rows(spatial.detect(model, image, v.CATEGORIES)))
        for rows in predicted.values():
            self.assertTrue(self.p.valid(rows, 391, 385))
        self.assertFalse(self.p.valid([[0, 0, 2, 2, .5, 1, -1, -1]]*501, 391, 385))

    def test_nearby_counts_and_ties(self):
        gt = [[x, 1, 2, 2, 1, c, 0, 0] for x, c in ((1, 1), (5, 1), (9, 1), (9, 2), (381, 1), (385, 1))]
        pred = [[x, 1, 2, 2, .8, 1, -1, -1] for x in (1, 5, 9, 381, 385)]
        out = self.p.nearby({"a": gt}, {"a": pred}, {"a": (400, 8)})
        self.assertEqual((out["crowded"], out["crowded_hits"]), (3, 3))
        self.assertEqual((out["pairs"], out["pair_hits"], out["hits"]), (2, 2, 5))
        self.assertEqual(self.p.hits(np.array([gt[0]]*2), np.array(pred[:1])), {1})

    def test_decision_requires_complete_paired_data(self):
        def row(ap, crowd):
            metrics = {k: ap for k in ("ap", "ap50", "ap75", "macro_ap", "ar500")}
            metrics["per_class"] = {"1": {"ap": ap}}
            nearby = dict(gt=10, hits=6, crowded=4, crowded_hits=crowd, pairs=2, pair_hits=0)
            return dict(metrics=metrics, nearby=nearby)
        reports = {s: dict(peak=row(1, 1), geometry=row(2, 2), none=row(3, 3)) for s in self.p.SEEDS}
        self.assertTrue(self.p.decide(reports, False)[2]["passed"])
        self.assertIsNone(self.p.decide({42: reports[42]}, True)[2]["passed"])
        for report in reports.values():
            report["geometry"]["nearby"]["crowded_hits"] = 1
        self.assertFalse(self.p.decide(reports, False)[2]["passed"])
        with self.assertRaisesRegex(ValueError, "Missing seed"):
            self.p.decide({42: reports[42]}, False)
