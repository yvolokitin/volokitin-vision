"""Known-answer tests for independent stride-four VV Query proposals."""

import unittest
from importlib.util import find_spec
from types import SimpleNamespace


@unittest.skipUnless(find_spec("torch"), "Requires PyTorch")
class DetailTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        from benchmarks import query_detail as module

        cls.t = torch
        cls.d = module
        cls.addClassCleanup(torch.set_rng_state, torch.get_rng_state())
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        self.t.default_generator.manual_seed(101)

    def grid(self, n=1):
        t = self.t
        fine = t.arange(8 * 12).float().view(1, 1, 8, 12).expand(n, 64, -1, -1)
        ctx = t.zeros(n, 256, 4, 6)
        enc = t.full((n, 30, 80), -5.0)
        enc[:, 8, 10] = 4.0
        enc[:, 15, 20] = 3.0
        enc[:, 29, 20] = 10.0
        return self.d.select(fine, ctx, enc, 2)

    def test_pyramid_uses_stride_eight_only_and_obeys_xy_axes(self):
        sites = self.grid()
        self.assertEqual(sites.detail[0, 0, :, 0].tolist(), [28, 29, 40, 41])
        self.assertEqual(sites.detail[0, 1, :, 0].tolist(), [54, 55, 66, 67])
        self.t.testing.assert_close(
            sites.centers[0, 0, -1], self.t.tensor([5.5 / 12, 3.5 / 8])
        )
        self.t.testing.assert_close(sites.unit, self.t.tensor([1 / 12, 1 / 8]))

    def test_intermediate_hook_is_removed_when_forward_fails(self):
        stage = self.t.nn.Identity()

        class Broken:
            backbone = SimpleNamespace(
                model=SimpleNamespace(encoder=SimpleNamespace(stages=[stage]))
            )

            def __call__(self, x):
                stage(x)
                raise RuntimeError("expected failure")

        with self.assertRaisesRegex(RuntimeError, "expected failure"):
            self.d.extract(Broken(), self.t.ones(1))
        self.assertFalse(stage._forward_hooks)

    def test_ownership_across_crowd_and_empty_photo(self):
        t, d = self.t, self.d
        sites = self.grid(2)
        gt = t.tensor([[0.35, 0.25, 0.43, 0.42], [0.4, 0.28, 0.48, 0.41]])
        y, z = d.assign(
            sites,
            [gt, t.empty(0, 4)],
            [t.tensor([2, 4]), t.empty(0, dtype=t.long)],
            [t.tensor([[0.0, 0.0, 1.0, 1.0]]), t.empty(0, 4)],
        )
        self.assertEqual(sorted(y[0].tolist()), [-2] * 6 + [2, 4])
        self.assertTrue((y[1] == -1).all())
        t.testing.assert_close(z[y == 2], gt[:1])
        out = d.DetailHead()(sites)
        loss = d.loss(out, y, z)
        loss.backward()
        self.assertTrue(loss.isfinite())
        with self.assertRaises(ValueError):
            d.assign(self.grid(), [gt], [t.tensor([2, 80])])

    def test_combination_only_adds_novel_nonduplicates(self):
        t, d = self.t, self.d
        boxes = t.tensor([[[0.2, 0.3, 0.1, 0.15]]])
        logits = t.full((1, 1, 80), -6.0)
        logits[0, 0, 2] = 3.0
        extra = t.full((1, 4, 80), -6.0)
        extra[0, :, 2] = t.tensor([3.0, 2.0, 4.0, -5.0])
        other = t.tensor(
            [
                [
                    [0.2, 0.3, 0.1, 0.15],
                    [0.6, 0.6, 0.1, 0.15],
                    [0.6, 0.6, 0.1, 0.15],
                    [0.4, 0.4, 0.1, 0.15],
                ]
            ]
        )
        out = d.Predictions(extra, t.full((1, 4), 2.0), other)
        scores, rect = d.combine(logits, boxes, out)
        self.assertTrue(t.equal(scores[:, :1], logits))
        self.assertTrue(t.equal(rect[:, :1], boxes))
        self.assertEqual(int((rect[..., 2] > 0).sum()), 2)
        t.testing.assert_close(rect[0, 1], other[0, 2])
        t.testing.assert_close(
            scores[0, 1, 2].sigmoid(), t.tensor(4.0).sigmoid() * t.tensor(2.0).sigmoid()
        )

    def test_recover_shifted_small_box_at_an_unseen_site(self):
        t, d = self.t, self.d
        model = d.DetailHead()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 38149)
        opt = t.optim.AdamW(model.parameters(), lr=0.004)

        def make(locations):
            b = len(locations)
            fine = t.zeros(b, 64, 16, 16)
            ctx = t.zeros(b, 256, 8, 8)
            enc = t.full((b, 64, 80), -6.0)
            truth = []
            for i, (x, y) in enumerate(locations):
                fine[i, 0, y, x] = 1.0
                ctx[i, 3, y // 2, x // 2] = 1.0
                enc[i, 8 * (y // 2) + x // 2, 2] = 1.0
                cx = x + 0.7
                cy = y + 0.25
                truth.append(
                    t.tensor([[cx - 1.0, cy - 0.75, cx + 1.0, cy + 0.75]]) / 16.0
                )
            sites = d.select(fine, ctx, enc, 4)
            labels = [t.tensor([2]) for _ in locations]
            return sites, *d.assign(sites, truth, labels)

        data, y, z = make([(4, 6), (7, 5), (10, 9), (11, 6)])
        test, labels, box = make([(9, 10)])
        for _ in range(120):
            opt.zero_grad(set_to_none=True)
            loss = d.loss(model(data), y, z)
            loss.backward()
            opt.step()
        with t.no_grad():
            pred = model(test)
            score = pred.quality.sigmoid() * pred.logits[..., 2].sigmoid()
            loc = score.argmax(1).item()
            self.assertEqual(labels[0, loc].item(), 2)
            self.assertGreater(float(score[0, loc]), 0.3)
            iou, _ = d.overlap(d.corners(pred.boxes[0, loc]), box[0, loc])
            self.assertGreater(float(iou), 0.80)
