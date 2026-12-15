"""COCO label mapping, single-view geometry and query competition invariants."""

import unittest
from importlib.util import find_spec


@unittest.skipUnless(
    find_spec("torch") and find_spec("torchvision"), "Install Field dependencies"
)
class QueryTests(unittest.TestCase):
    def setUp(self):
        import torch

        from benchmarks import query_head as q
        from benchmarks import query_source as src

        self.t = torch
        self.q = q
        self.src = src
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(47)
        self.x = [torch.randn(2, 7, c) for c in [256, 256, 132]]
        self.x += [torch.rand(2, 7, 4) for _ in range(2)]

    def test_permutation_and_batch_independence(self):
        q = self.q
        t = self.t
        model = q.QueryHead("joint").eval()
        with t.no_grad():
            for m in [model.confidence, model.displace, model.reclassify]:
                m.weight.normal_(0, 0.1)
        order = t.randperm(7)
        out = model(*self.x)
        other = model(*(x[:1, order] for x in self.x))
        for full, partial in zip(out, other, strict=True):
            t.testing.assert_close(full[:1, order], partial)

    def test_initialization_and_gradients(self):
        t = self.t
        for kind in self.q.KINDS:
            net = self.q.QueryHead(kind)
            s, b = net(*self.x)
            t.testing.assert_close(s, net.semantic(self.x[0]))
            t.testing.assert_close(b, self.x[-1])
            targets = t.rand(2, 7, 80)
            gt = t.cat((self.src.xyxy(self.x[-2]), t.ones(2, 7, 1)), -1)
            loss = self.q.objective(s, b, targets, gt, s.detach())
            loss.backward()
            self.assertTrue(t.isfinite(loss))
            self.assertTrue(net.confidence.weight.grad.abs().sum() > 0)
            self.assertIsNone(net.semantic.weight.grad)
            if kind == "joint":
                self.assertTrue(net.displace.weight.grad.abs().sum() > 0)
                self.assertTrue(net.reclassify.weight.grad.abs().sum() > 0)

    def test_neighbors_own_query_excluded(self):
        t = self.t
        boxes = t.tensor([[[0.5, 0.5, 0.5, 0.5]] * 3])
        z = t.tensor([[[4.0, 0.0], [2.0, 0.0], [0.0, 3.0]]])
        features = self.q.relations(boxes, z)
        self.assertAlmostEqual(features[0, 0, 0].item(), t.tensor(2.0).sigmoid().item())
        self.assertAlmostEqual(features[0, 0, 1].item(), t.tensor(3.0).sigmoid().item())
        self.assertEqual(self.q.relations(boxes[:, :1], z[:, :1]).abs().sum(), 0)

    def test_scrambled_class_ids_and_crop(self):
        t = self.t
        boxes = t.tensor(
            [[0.25, 0.25, 0.5, 0.5], [0.5, 0.5, 0.5, -0.05], [0.75, 0.75, 0.75, 0.75]]
        )
        z = t.full((3, 80), -8.0)
        z[0, 0] = 4.0
        z[1, 2] = 8.0
        z[2, -1] = 2.0
        d = self.src.detections(73, (640, 320), z, boxes)
        self.assertEqual(len(d), 100)
        self.assertEqual([x["category_id"] for x in d[:2]], [1, 90])
        self.assertEqual(d[0]["bbox"], [0.0, 0.0, 320.0, 160.0])
        self.assertEqual(d[1]["bbox"], [240.0, 120.0, 400.0, 200.0])
        z[0, 0] = float("nan")
        with self.assertRaises(ValueError):
            self.src.detections(73, (640, 320), z, boxes)

    def test_crowd_mask_has_zero_gradient(self):
        t = self.t
        scores = t.zeros(1, 2, 80, requires_grad=True)
        y = t.zeros_like(scores)
        y[:, 1] = -1
        self.q.objective(
            scores, t.rand(1, 2, 4), y, t.zeros(1, 2, 5), scores.detach()
        ).backward()
        self.assertTrue(scores.grad[:, 0].sum() > 0)
        self.assertEqual(scores.grad[:, 1].abs().sum(), 0)

    def test_full_mask_retains_unlikely_positives_and_stabilizes_negatives(self):
        t = self.t
        prior = t.tensor([[[1.0, -8.0, -10.0, -10.0]]])
        target = t.tensor([[[0.0, 0.9, 0.0, -1.0]]])
        boxes = t.tensor([[[0.5, 0.5, 0.3, 0.3]]])
        for full in (False, True):
            scores = (prior + 0.25).requires_grad_()
            self.q.objective(
                scores, boxes, target, t.zeros(1, 1, 5), prior, full=full
            ).backward()
            g = scores.grad.flatten()
            self.assertEqual(g[-1].item(), 0.0)
            if full:
                self.assertLess(g[1].item(), 0)
                self.assertGreater(g[2].item(), 0)
            else:
                self.assertEqual(g[1:].abs().sum(), 0)
