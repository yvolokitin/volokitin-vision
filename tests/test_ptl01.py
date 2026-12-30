"""Data-free checks of experiments/ptl01. No detector accuracy is measured."""

import unittest

import numpy as np

try:
    import torch

    from experiments.ptl01 import distill, stats
    from volokitin_vision.detectors.field.v04 import learn
    from volokitin_vision.detectors.field.v04.model import K, S
except ImportError as error:
    raise unittest.SkipTest(f"Missing dependency: {error}") from error


def outputs(side, batch=2, classes=5, seed=0):
    """Random head maps with a few confident cells."""
    g = torch.Generator().manual_seed(seed)
    out = []
    for s in S:
        n = side // s
        out.append(
            (
                torch.randn(batch, classes, n, n, generator=g) * 2 - 3,
                torch.randn(batch, 4 * K, n, n, generator=g),
            )
        )
    return out


def targets(side, batch=2):
    parts = []
    for i in range(batch):
        y = np.zeros((learn.MAX_BOXES + 1, 6), np.float32)
        y[0, 1:5] = 0, 0, side, side
        y[1] = 1, 20 + i, 24, 90, 100, 1
        y[2] = 3, 60, 70, 76, 88, 1
        y[3] = 2, 100, 20, 120, 50, 2
        parts.append(learn.assign(y, side))
    size = 64
    rows = np.zeros((batch, size, 8), np.float32)
    for i, (_, p) in enumerate(parts):
        rows[i, : len(p)] = p
    return torch.from_numpy(np.stack([m for m, _ in parts])), torch.from_numpy(rows)


class Loss(unittest.TestCase):
    def setUp(self):
        self.out = outputs(128)
        self.mask, self.rows = targets(128)

    def test_no_teacher_is_the_release_loss(self):
        a, _ = learn.loss(self.out, self.mask, self.rows, 1.0)
        b, _ = distill.loss(self.out, self.mask, self.rows)
        self.assertAlmostEqual(float(a), float(b), places=4)

    def test_empty_teacher_without_blending_changes_nothing(self):
        xy, stride = [], []
        for s in S:
            n = 128 // s
            a = torch.arange(n * n)
            xy.append(torch.stack([a % n, a // n], 1).float().add(0.5) * s)
            stride.append(torch.full((n * n,), float(s)))
        points = torch.cat(xy), torch.cat(stride)
        a, _ = distill.loss(self.out, self.mask, self.rows)
        teacher = torch.zeros(2, distill.TEACHER, 6)
        b, _ = distill.loss(self.out, self.mask, self.rows, teacher, points, top=100, blend=0.0)
        self.assertAlmostEqual(float(a), float(b), places=4)


class Pace(unittest.TestCase):
    def test_cycles_repeat_one_curve(self):
        one = [distill.pace(s, 600, 1e-4) for s in range(600)]
        self.assertAlmostEqual(max(one), 1e-4)
        self.assertLess(one[-1], 1.1e-6)
        self.assertLess(one[0], 2e-6)
        self.assertEqual([distill.pace(s, 1800, 1e-4, 3) for s in range(1800)], one * 3)


class PseudoLabels(unittest.TestCase):
    def test_labels_ignored_rows_and_twins(self):
        cut = np.full(80, 0.5, np.float32)
        rows = np.array([
            [3, 10, 10, 50, 50, 0.9],
            [7, 11, 10, 50, 50, 0.8],   # the same box under another class
            [3, 60, 60, 90, 90, 0.3],   # uncertain
            [3, 10, 10, 50, 36, 0.4],   # uncertain duplicate of the first label
            [4, 60, 10, 90, 40, 0.2],   # below half of the cut
            [5, 20, 20, 20, 40, 0.7],   # empty
        ], np.float32)
        got = distill.pseudo(rows, cut)
        np.testing.assert_array_equal(got, [[3, 10, 10, 50, 50, 0], [3, 60, 60, 90, 90, 1]])
        self.assertEqual(distill.pseudo(rows[4:5], cut).shape, (0, 6))


class SetRank(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from experiments.ptl01 import setrank
        except ImportError as error:
            raise unittest.SkipTest(f"Missing dependency: {error}") from error
        cls.m = setrank

    def test_goals_are_one_to_one_and_respect_ignored_rows(self):
        box = np.array([[0, 0, 10, 10], [0, 0, 10, 9], [40, 40, 44, 44], [40, 40, 60, 58], [80, 80, 90, 90]], float)
        cls = np.array([1, 1, 2, 2, 1])
        truth = np.array([[1, 0, 0, 10, 10, 0], [2, 40, 40, 60, 60, 1]], float)
        # A crowd hides the small box inside it. A single uncertain object does not.
        np.testing.assert_allclose(self.m.goal(box, cls, truth), [1, 0, -1, -1, 0])
        np.testing.assert_allclose(self.m.goal(box, cls, truth, crowd=False), [1, 0, 0, -1, 0])
        self.assertAlmostEqual(float(self.m.goal(box[1:2], cls[1:2], truth)[0]), 0.9, places=6)

    def test_head_starts_as_identity_and_ignores_candidate_order(self):
        torch.manual_seed(2)
        n = 12
        low = torch.rand(1, n, 2) * 400
        x = [torch.cat([low, low + 20 + 100 * torch.rand(1, n, 2)], -1), torch.randint(0, 80, (1, n)), torch.randn(1, n),
             torch.randint(0, 4, (1, n)), torch.randn(1, n, self.m.FACTS), torch.randn(1, n, self.m.WIDE), torch.ones(1, n, dtype=torch.bool)]
        net = self.m.SetHead().eval()
        self.assertTrue(torch.equal(net(*x), x[2]))
        torch.nn.init.normal_(net.out[1].weight)
        turn = torch.randperm(n)
        with torch.no_grad():
            y = net(*x)
            np.testing.assert_allclose(y[:, turn], net(*[v[:, turn] for v in x]), atol=1e-4)
            # An empty slot may hold anything.
            x[-1][0, -1] = False
            a = net(*x)[0, :-1]
            x[5][0, -1] = 50
            np.testing.assert_allclose(a, net(*x)[0, :-1], atol=1e-4)


class Features(unittest.TestCase):
    def test_cost_ignores_scale_and_offset(self):
        from experiments.ptl01 import feature

        torch.manual_seed(3)
        maps = [torch.randn(2, 6, 64 // s, 64 // s) for s in S]
        same = [torch.nn.Identity()] * len(feature.LEVELS)
        shifted = [maps[k] * 3 + 5 for k in feature.LEVELS]
        self.assertAlmostEqual(float(feature.cost(maps, same, shifted)), 0, places=5)
        self.assertAlmostEqual(float(feature.cost(maps, same, [-t for t in shifted])), 2, places=5)


class Bootstrap(unittest.TestCase):
    def test_unit_weights_match_cocoeval(self):
        try:
            from pycocotools.coco import COCO
            from pycocotools.cocoeval import COCOeval
        except ImportError:
            self.skipTest("pycocotools is not installed")
        rng = np.random.default_rng(3)
        ann, det = [], []
        for image in range(1, 31):
            for _ in range(rng.integers(1, 6)):
                x, y, w, h = rng.uniform(5, 60, 4)
                c = int(rng.integers(1, 4))
                ann.append(dict(id=len(ann) + 1, image_id=image, category_id=c, bbox=[x, y, w, h], area=w * h, iscrowd=0))
                shift = rng.normal(0, 4, 4)
                det.append([image, x + shift[0], y + shift[1], w + abs(shift[2]), h + abs(shift[3]), rng.random(), c])
        gt = COCO()
        gt.dataset = dict(
            images=[dict(id=i) for i in range(1, 31)],
            annotations=ann,
            categories=[dict(id=i, name=str(i)) for i in (1, 2, 3)],
        )
        gt.createIndex()
        ev = COCOeval(gt, gt.loadRes(np.array(det)), "bbox")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
        self.assertAlmostEqual(stats.ap(stats.pack(ev)), 100 * ev.stats[0], places=9)
        self.assertEqual(stats.averaged([ev], [ev, ev], draws=4, workers=1)["high"], 0)


class Graph(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from experiments.ptl01 import fast
        except ImportError as error:
            raise unittest.SkipTest(f"OpenVINO is not installed: {error}") from error
        from volokitin_vision.detectors.field.v04.model import FieldNet

        torch.manual_seed(1)
        cls.fast = fast
        cls.net = FieldNet(80).eval().requires_grad_(False)
        cls.x = torch.randint(0, 256, (1, 128, 128, 3), dtype=torch.uint8)

    def test_finite_stem_is_bit_exact(self):
        stem = self.net.trunk["stem"]
        inner = getattr(stem, "inner", stem)
        x = torch.randn(2, 3, 96, 96)
        self.assertTrue(torch.equal(inner(x), self.fast.FiniteStem(inner)(x)))

    def test_selection_in_the_graph_equals_the_release_decoder(self):
        size = [128, 97]
        with torch.no_grad():
            want = learn.decode(self.net(self.x.permute(0, 3, 1, 2).float()), [size], 800)[0].numpy()
            slim = self.fast.Slim(self.net, side=128)
            got = self.fast.finish(*(t[0].numpy() for t in slim(self.x, torch.tensor([size]).float())), size, side=128)

        def ordered(r):
            r = r[r[:, 5] > 0]
            return r[np.lexsort(np.round(r, 3).T)]

        want, got = ordered(want), ordered(got)
        self.assertEqual(want.shape, got.shape)
        np.testing.assert_allclose(want, got, atol=1e-3)


if __name__ == "__main__":
    unittest.main()
