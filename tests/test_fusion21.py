"""Cross-view geometry and controls on a deterministic synthetic frame."""
from importlib.util import find_spec
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image


@unittest.skipUnless(find_spec("torch") and find_spec("torchvision"), "Requires PyTorch and torchvision")
class FusionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from benchmarks import fusion21, votes22
        cls.f, cls.v, cls.torch = fusion21, votes22, torch
        cls.old = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        cls.torch.set_num_threads(cls.old)

    def setUp(self):
        self.size = (101, 81)
        self.rows = np.array([[10, 10, 30, 30, .9, 0, 0],
                              [11, 10, 31, 30, .6, 0, 1],
                              [10, 10, 30, 30, .8, 1, 0],
                              [35, 38, 41, 46, .001, 0, 2]], dtype=np.float64)

    def test_offsets_per_view_and_zero_based_classes(self):
        class Fixture:
            def raw(self, images):
                for _ in images:
                    yield [0]*300, [(0, 0, 3, 5)]*300, [.8]*300
        rows = self.f.proposals(Fixture(), Image.new("RGB", self.size))
        self.assertEqual(self.f.windows(*self.size)[-1], (44, 35, 101, 81))
        np.testing.assert_equal(rows[-1, :4], [44, 35, 47, 40])
        self.assertEqual(self.f.detections(rows[-1:])[0], [44, 35, 3, 5, .8, 1, -1, -1])
        rows[-1, 5] = 10
        with self.assertRaises(ValueError):
            self.f.validate(rows)

    def test_anchors_and_peers_never_cross_classes(self):
        f, v = self.f, self.v
        self.assertEqual(len(f.merge(self.rows, self.size, "whole")), 2)
        self.assertEqual(len(f.merge(self.rows, self.size, "tiles")), 1)
        nms = f.merge(self.rows, self.size, "nms")
        np.testing.assert_equal(nms, self.rows[[0, 2]])
        x, vote = f.encode(self.rows, self.size)
        self.assertEqual(x.shape, (4, 22))
        self.assertAlmostEqual(float(vote[0, 0]), 19/21)
        self.assertEqual(float(vote[2:].abs().sum()), 0)
        data = v.features(self.rows, self.size)
        result = v.refine(data, self.size)
        self.assertAlmostEqual(result[0, 0], 10.4, places=5)
        np.testing.assert_equal(result[1], nms[1])
        self.assertEqual(len(f.merge(self.rows[:0], self.size, "nms")), 0)

    def test_mask_and_quality_targets(self):
        frame = SimpleNamespace(rows=[(10, 10, 20, 20, 1, 1, 0, 0), (32, 34, 20, 20, 0, 0, 0, 0)])
        mask, target = self.f.supervision(frame, self.size, self.rows)
        self.assertEqual(mask.tolist(), [True, True, True, False])
        self.assertAlmostEqual(float(target[0, 0]), 1.)
        self.assertAlmostEqual(float(target[1, 0]), .9)
        self.assertAlmostEqual(float(target[2, 0]), 0.)
        self.assertAlmostEqual(float(target[1, 2]), -.05)

    def test_identical_schedule_and_no_peer_control(self):
        frame = SimpleNamespace(rows=[(10, 10, 20, 20, 1, 1, 0, 0)])
        for method in (self.f, self.v):
            if method == self.f:
                rows = self.rows
                x, votes = method.encode(rows, self.size)
            else:
                rows, x, votes = method.features(self.rows, self.size)
            _, target = self.f.supervision(frame, self.size, rows)
            data = (x, votes, target)
            model, stats = method.fit(data, False, 42, steps=3)
            _, other = method.fit(data, True, 42, steps=3)
            self.assertEqual(stats["batches_sha256"], other["batches_sha256"])
            self.assertEqual(stats["parameters"], other["parameters"])
            self.torch.testing.assert_close(model(x, votes), model(x, votes+1))
        with self.assertRaises(ValueError):
            self.f.merge(self.rows, self.size, "cross", self.f.Fusion(False))

    def test_weighted_votes_ignore_the_own_view(self):
        a = self.rows.copy()
        a[:, 6] = 0
        data = self.v.features(a, self.size)
        self.assertEqual(float(data[2].sum()), 0.)
        np.testing.assert_equal(self.v.refine(data, self.size), data[0])
