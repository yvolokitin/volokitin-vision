"""Data-free checks of experiments/ptl01. No detector accuracy is measured."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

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


class Weights(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from experiments.ptl01 import lab, soup
        except ImportError as error:
            raise unittest.SkipTest(f"Missing dependency: {error}") from error
        cls.lab, cls.soup = lab, soup

    def test_average_keeps_counters_and_refuses_other_statistics(self):
        one = {"a.weight": torch.tensor([1.0, 2.0]), "n.running_mean": torch.tensor([3.0]), "n.num": torch.tensor(7)}
        with tempfile.TemporaryDirectory() as folder:
            files = [Path(folder) / f"{k}.pt" for k in range(3)]
            torch.save(one, files[0])
            torch.save({"state": one | {"a.weight": torch.tensor([3.0, 6.0])}}, files[1])
            torch.save(one | {"n.running_mean": torch.tensor([4.0])}, files[2])
            got = self.soup.blend(files[:2])
            torch.testing.assert_close(got["a.weight"], torch.tensor([2.0, 4.0]))
            self.assertEqual(got["n.num"], 7)
            with self.assertRaises(ValueError):
                self.soup.blend(files)
            torch.save(one | {"a.weight": torch.tensor([1.0, 2.0, 3.0])}, files[2])
            with self.assertRaisesRegex(ValueError, "Other tensors"):
                self.soup.blend([files[0], files[2]])

    def test_weights_select_their_backbone(self):
        from volokitin_vision.detectors.field.v04.model import FieldNet as B1
        from volokitin_vision.detectors.field.v05.model import FieldNet as B2

        for kind in (B1, B2):
            self.assertIs(type(self.lab.network(kind(80).state_dict(), "cpu")), kind)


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


class SetDecoder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import scipy  # noqa: F401

            from experiments.ptl01 import joint
            from volokitin_vision.detectors.field.v04.model import FieldNet
        except ImportError as error:
            raise unittest.SkipTest(f"Missing dependency: {error}") from error
        torch.manual_seed(4)
        cls.m, cls.base = joint, FieldNet(80).eval()
        cls.x = torch.rand(2, 3, 160, 160) * 255
        cls.y = torch.zeros(2, learn.MAX_BOXES + 1, 6)
        cls.y[0, 1:4] = torch.tensor([[3, 10, 20, 70, 90, 1], [5, 80, 80, 150, 140, 1], [7, 0, 0, 160, 160, 2]]).float()

    def test_decoder_starts_as_the_dense_prediction_and_one_image_may_be_empty(self):
        net = self.m.Joint(self.base).eval()
        dense, out = net(self.x)
        self.assertEqual(len(out), self.m.DEPTH + 1)
        for a, b in zip(out[-1], out[0], strict=True):
            np.testing.assert_allclose(a.detach(), b, atol=2e-3)
        # The best cell of every image is always a query.
        top = torch.cat([v[0].flatten(1) for v in dense], 1).amax(1)
        np.testing.assert_allclose(out[0][0].flatten(1).amax(1), top.detach(), atol=1e-5)
        for a, b in zip(dense, self.base(self.x), strict=True):
            self.assertTrue(torch.equal(a[0], b[0]))
        value, parts = self.m.loss(out[1:], self.y, 160)
        self.assertTrue(torch.isfinite(value))
        self.assertEqual(len(parts), self.m.DEPTH)
        self.assertEqual(self.m.decode(out, 160).shape, (2, 100, 6))

    def test_spare_places_stay_empty(self):
        side, cells = 160, sum((160 // s) ** 2 for s in S)
        raw = torch.full((1, cells, 80), -9.0)
        raw[0, :40, 3] = torch.linspace(4, 2, 40)
        geo = torch.zeros(1, cells, 4 * K)
        geo.reshape(1, cells, 4, K)[..., -1] = 20.0
        # The first forty cells of the finest map predict nearly the same large box.
        _, _, start, box = self.m.queries(raw, geo, side, thin=0.2)
        live = start.amax(-1) > self.m.EMPTY
        self.assertLess(int(live.sum()), self.m.QUERIES)
        iou = self.m.overlaps(self.m.corners(box[0, live[0]])[:, None], self.m.corners(box[0, live[0]])[None])[0]
        same = start[0, live[0]].argmax(-1)
        apart = iou.fill_diagonal_(0)[same[:, None] == same[None]]
        self.assertLessEqual(float(apart.max()), 0.2 + 1e-4)
        self.assertAlmostEqual(float(start.max()), 4.0, places=5)

    def test_padding_never_becomes_a_query(self):
        side, cells = 160, sum((160 // s) ** 2 for s in S)
        xy = torch.cat([torch.stack([torch.arange(n * n) % n, torch.arange(n * n) // n], 1).add(0.5) * s for s, n in ((s, side // s) for s in S)])
        frame = torch.tensor([[40.0, 24.0, 120.0, 160.0], [0.0, 0.0, 160.0, 96.0]])
        # Every cell outside the picture is more confident than every cell inside.
        inside = ((xy >= frame[:, None, :2]) & (xy < frame[:, None, 2:])).all(-1)
        raw = torch.where(inside[..., None], -3.0, 5.0) + torch.linspace(0, 1, 80)
        cell, _, start, _ = self.m.queries(raw, torch.zeros(2, cells, 4 * K), side, frame)
        live = start.amax(-1) > self.m.EMPTY
        self.assertTrue(live.any(1).all())
        self.assertTrue(inside.gather(1, cell)[live].all())
        # Ties need not select the same cells in a batch and a single image.
        # Rank the cells distinctly and give each box a radius of one stride
        # so NMS keeps every valid cell, including those near the boundary.
        ranked = raw + torch.linspace(0, 0.5, cells)[None, :, None]
        geo = torch.zeros(2, cells, 4, K)
        geo[..., 2] = 100.0  # project uses bin index minus one
        geo = geo.flatten(2)
        batch = self.m.queries(ranked, geo, side, frame)
        # Width and height alone mean a picture in the upper left corner.
        single = self.m.queries(ranked[1:], geo[1:], side, frame[1:, 2:])
        for i in range(len(frame)):
            expected = inside[i].nonzero().flatten().flip(0)[:self.m.QUERIES]
            self.assertTrue(torch.equal(batch[0][i], expected))
            self.assertTrue((batch[2][i].amax(-1) > self.m.EMPTY).all())
        self.assertTrue(torch.equal(single[0], batch[0][1:]))
        self.assertTrue(torch.equal(single[2], batch[2][1:]))

    def test_training_hides_the_padding_of_a_shifted_picture(self):
        from experiments.ptl01 import joint_train

        y = self.y.clone()
        y[:, 0, 1:5] = torch.tensor([[40.0, 24.0, 120.0, 160.0], [0.0, 0.0, 160.0, 96.0]])
        seen = []
        joint_train.predict(lambda px, frame: seen.append((px.shape, frame)), torch.zeros(2, 160, 160, 3, dtype=torch.uint8), y)
        self.assertEqual(tuple(seen[0][0]), (2, 3, 160, 160))
        self.assertTrue(torch.equal(seen[0][1], y[:, 0, 1:5]))

    def test_only_the_joint_arm_reaches_the_backbone(self):
        for detach in (False, True):
            net = self.m.Joint(self.base, detach=detach).eval()
            net.zero_grad()
            # Every correction starts at zero, so open it for this check.
            for last in [*net.score, *(m[-1] for m in net.move)]:
                torch.nn.init.normal_(last.weight, std=0.01)
            self.m.loss(net(self.x)[1][1:], self.y, 160)[0].backward()
            reached = any(p.grad is not None and p.grad.abs().sum() > 0 for p in net.base.trunk.parameters())
            self.assertEqual(reached, not detach)
            self.assertTrue(all(p.grad is not None for p in net.new()))

    def test_matching_is_one_to_one_and_exact_boxes_cost_nothing(self):
        want = self.y[0, 1:3, 1:5] / 160
        box = torch.rand(2, 12, 4) * 0.1 + 0.05
        box[0, 4:6] = torch.cat([(want[:, :2] + want[:, 2:]) / 2, want[:, 2:] - want[:, :2]], -1)
        raw = torch.full((2, 12, 80), -12.0)
        raw[0, 4, 3] = raw[0, 5, 5] = 12.0
        out = [(raw, box)] * 2
        pick = self.m.match(out, [self.y[0, 1:3], self.y[1, 1:1]], 160)
        self.assertEqual(pick[1].tolist(), [[0, 4, 0], [0, 5, 1]])
        value, parts = self.m.loss(out, self.y, 160)
        self.assertLess(float(value), 1e-3)
        # A confident wrong class is an error, unless the query lies inside an ignored region of that class.
        raw[0, 9, 7] = 6.0
        self.assertLess(float(self.m.loss(out, self.y, 160)[0]), 1e-3)
        raw[0, 9, 8] = 6.0
        self.assertGreater(float(self.m.loss(out, self.y, 160)[0]), 1)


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
        row = self.compared(self.net, [128, 97])
        self.assertEqual((row["outside"], row["near_tie"], row["score"], row["pixel"]), (0, 0, 0, 0))

    def compared(self, net, size, fixed=True):
        from experiments.ptl01 import place

        x = self.x if fixed else torch.zeros(1, 128, 128, 3, dtype=torch.uint8)
        with torch.no_grad():
            maps = [t.numpy() for pair in net(x.permute(0, 3, 1, 2).float()) for t in pair]
            out = [t[0].numpy() for t in self.fast.Slim(net, side=128)(x, torch.tensor([size]).float())]
        return place.difference(place.on_host(maps, size), place.in_graph(out, size, 128))[0]

    def test_every_module_is_found_in_the_exported_graph(self):
        from experiments.ptl01 import int8
        from volokitin_vision.detectors.field.v04.model import FieldNet

        state = {k: v.clone() for k, v in FieldNet(80).state_dict().items()}
        names = int8.layers(self.fast.convert(state, side=128, slim=True), state)
        self.assertEqual(len(set(names.values())), len(names))
        self.assertEqual(sum(k.startswith("project.3") for k in names), 4)

    def test_padding_stays_out_of_a_narrow_frame(self):
        class Example(torch.nn.Module):
            # Every score is different, and the padding below row 32 scores highest.
            def __init__(self):
                super().__init__()
                self.trunk, self.maps, first = torch.nn.ModuleDict({"stem": torch.nn.Identity()}), [], 0
                for s in S:
                    n = 128 // s
                    score = (torch.arange(first, first + n * n * 80).float() / 2**17).reshape(1, n, n, 80).permute(0, 3, 1, 2).clone()
                    score[:, :, (torch.arange(n) + 0.5) * s >= 32] += 8
                    self.maps.append((score, torch.zeros(1, 4 * K, n, n)))
                    first += n * n * 80

            def forward(self, x):
                return self.maps

        # 340 valid cells for 800 places, then more cells than places.
        for height in (32, 97):
            row = self.compared(Example(), [128, height], fixed=False)
            self.assertEqual((row["pairs"], row["score"], row["pixel"], row["after_nms"]), (0, 0, 0, 0), height)

    def test_pairs_above_the_last_place_are_not_excused(self):
        from experiments.ptl01 import place

        def side(pairs, logits):
            rows = np.zeros((len(pairs), 6), np.float32)
            rows[:, 2:4], rows[:, 4] = 10, pairs
            rows[:, 5] = 1 / (1 + np.exp(-np.array(logits)))
            return np.array(pairs), np.array(logits, np.float32), rows

        tie = place.difference(side([1, 2, 3], [2, 1, 0]), side([1, 2, 4], [2, 1, 0]))[0]
        self.assertEqual((tie["exact_tie"], tie["outside"]), (2, 0))
        lost = place.difference(side([1, 2, 3], [2, 1, 0]), side([1, 3, 4], [2, 0, 0]))[0]
        self.assertEqual((lost["exact_tie"], lost["outside"]), (1, 1))


class Cache(unittest.TestCase):
    def test_a_cache_of_other_weights_is_refused(self):
        from experiments.ptl01 import lab, validate

        with tempfile.TemporaryDirectory() as folder, mock.patch.object(lab, "CACHE", Path(folder)):
            np.save(Path(folder) / "A-holdout-f32.npy", np.ones((2, 800, 6)))
            digest = lab.sha(Path(folder) / "A-holdout-f32.npy")
            with mock.patch.object(lab, "identity", return_value={"weights": "a"}):
                with self.assertRaises(SystemExit):
                    validate.proposals("A", "a.pt", "torch", "holdout", "letterbox")
                note = {"key": {"weights": "a"}, "seconds": 2.5, "sha256": digest}
                (Path(folder) / "A-holdout-f32.json").write_text(json.dumps(note))
                tops, cached, seconds = validate.proposals("A", "a.pt", "torch", "holdout", "letterbox")
                self.assertEqual((tops.sum(), cached, seconds), (9600, True, 2.5))
                # The array changed after the note was written, or it has another shape.
                np.save(Path(folder) / "A-holdout-f32.npy", np.zeros((2, 800, 6)))
                with self.assertRaisesRegex(SystemExit, "changed"):
                    validate.proposals("A", "a.pt", "torch", "holdout", "letterbox")
                np.save(Path(folder) / "A-holdout-f32.npy", np.ones(3))
                note["sha256"] = lab.sha(Path(folder) / "A-holdout-f32.npy")
                (Path(folder) / "A-holdout-f32.json").write_text(json.dumps(note))
                with self.assertRaisesRegex(SystemExit, "shape"):
                    validate.proposals("A", "a.pt", "torch", "holdout", "letterbox")
                np.save(Path(folder) / "A-holdout-f32.npy", np.ones((2, 800, 6)))
                note["sha256"] = digest
                (Path(folder) / "A-holdout-f32.json").write_text(json.dumps(note))
            with mock.patch.object(lab, "identity", return_value={"weights": "b"}), self.assertRaises(SystemExit):
                validate.proposals("A", "a.pt", "torch", "holdout", "letterbox")


class Voc(unittest.TestCase):
    def test_score_reads_a_release_checkpoint(self):
        try:
            from experiments.ptl01 import fast, lab, voc
        except ImportError as error:
            self.skipTest(f"Missing dependency: {error}")
        seen = []
        with tempfile.TemporaryDirectory() as folder:
            torch.save({"format": "vv-field-0.4.0", "state": {"w": torch.ones(2)}}, Path(folder) / "release.pt")
            with (
                mock.patch.object(voc, "DATA", Path(folder)),
                mock.patch.object(lab, "CACHE", Path(folder)),
                mock.patch.object(fast, "convert", side_effect=lambda state, slim: seen.append(state)),
                mock.patch.object(fast, "compiled"),
                mock.patch.object(fast, "proposals", return_value=np.zeros((1, 800, 6), np.float32)),
            ):
                voc.score(["R=release.pt"])
            self.assertTrue((Path(folder) / "R-voc-f32.npy").exists())
        self.assertEqual(list(seen[0]), ["w"])


if __name__ == "__main__":
    unittest.main()
