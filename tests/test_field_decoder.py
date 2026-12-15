"""Numerical checks for the single-view VV Field decoder."""

import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path


@unittest.skipUnless(
    find_spec("torch") and find_spec("torchvision"), "Install Field dependencies"
)
class DecoderTest(unittest.TestCase):
    def setUp(self):
        import torch

        from benchmarks import field_decoder as d
        from benchmarks import field_decoder_data as data
        from benchmarks import field_decoder_fit as fit

        self.t, self.d, self.data, self.fit = torch, d, data, fit
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(477)
        self.rows = torch.randn(2, 7, 42)
        self.rows[..., :6] = torch.tensor([5, 10, 20, 30, 1, 0.6])
        self.rows[..., 4] = torch.arange(7)
        self.rows[..., 5] = torch.linspace(0.88, 0.02, 7)
        self.vis = torch.randn(2, 7, data.SIZE)
        self.sizes = [(30, 40), (35, 50)]

    def test_scales_and_coordinates(self):
        t = self.t
        maps = []
        for stride, channels in zip((4, 8, 16, 32), self.data.CHANNELS, strict=True):
            side = 640 // stride
            px = (t.arange(side) + 0.5) * stride
            field = px[None, :] + 2 * px[:, None]
            maps.append(field[None, None].expand(1, channels, -1, -1))
        boxes = t.tensor([[[100.0, 100.0, 300.0, 500.0]]])
        result = self.data.sample_maps(maps, boxes)
        self.assertEqual(result.shape, (1, 1, 1600))
        expected = t.tensor([800.0, 720.0, 480.0, 880.0, 1120.0])
        for a, width in zip(
            result.split([5 * c for c in self.data.CHANNELS], -1),
            self.data.CHANNELS,
            strict=True,
        ):
            t.testing.assert_close(a.view(5, width)[:, 0], expected)

    def test_new_heads_copy_proposals_and_ignore_padding(self):
        t = self.t
        self.rows[1, -1] = 0
        for kind in self.d.KINDS:
            net = self.d.Decoder(kind).eval()
            p = net(self.rows, self.vis)
            refined = self.d.results(self.rows, p, self.sizes, "joint")
            self.assertEqual([len(x) for x in refined], [7, 6])
            for i, arr in enumerate(refined):
                t.testing.assert_close(t.from_numpy(arr), self.rows[i, : len(arr), :6])
            self.assertLess(self.d.count(net) + 9838084, 10_000_000)

    def activated(self):
        net = self.d.Decoder("context").eval()
        self.t.nn.init.normal_(net.prediction[-1].weight, std=0.1)
        return net

    def test_permutation_and_batch_independence(self):
        t = self.t
        net = self.activated()
        idx = t.randperm(7)
        first = net(self.rows, self.vis)
        second = net(self.rows[1:, idx], self.vis[1:, idx])
        for x, y in zip(first, second, strict=True):
            t.testing.assert_close(x[1:, idx], y, atol=2.0e-6, rtol=1.0e-5)

    def test_zero_padded_neighbor_cannot_affect_scores(self):
        t = self.t
        net = self.activated()
        self.rows[:, -1] = 0
        full = net(self.rows, self.vis)
        short = net(self.rows[:, :-1], self.vis[:, :-1])
        for x, y in zip(full, short, strict=True):
            t.testing.assert_close(x[:, :-1], y)
        x = self.rows * 0
        empty = net(x, self.vis)
        self.assertTrue(all(t.isfinite(a).all() for a in empty))
        self.assertTrue(
            all(
                len(item) == 0 for item in self.d.results(x, empty, self.sizes, "joint")
            )
        )

    def test_both_attention_paths_receive_gradients(self):
        t = self.t
        net = self.activated()
        maps = self.vis.requires_grad_()
        loss = self.d.objective(net(self.rows, maps), t.full((2, 7, 6), 0.25))
        loss.backward()
        for weights in (
            net.read.query.weight,
            net.message.qkv.weight,
            net.message.bias,
            maps,
        ):
            self.assertTrue(t.isfinite(weights.grad).all())
            self.assertGreater(weights.grad.abs().max().item(), 0)

    def test_mask_and_no_positive_batch(self):
        t = self.t
        y = t.zeros(2, 7, 6)
        y[0, :, 0] = -1
        z = t.rand(2, 7, requires_grad=True)
        b = t.rand(2, 7, 4, requires_grad=True)
        self.d.objective((z, b), y).backward()
        self.assertEqual(z.grad[0].abs().sum(), 0)
        self.assertGreater(z.grad[1].sum(), 0)
        self.assertEqual(b.grad.abs().sum(), 0)

    def test_clipping_and_stable_order(self):
        t = self.t
        p = (t.zeros(2, 7), t.full((2, 7, 4), 0.15))
        self.rows[:, :, 2:4] = t.tensor([30, 40])
        a, b = self.d.results(self.rows, p, self.sizes, "joint")
        self.assertEqual(a[0, 2], 30)
        self.assertEqual(b[0, 2], 33.75)
        self.assertEqual(list(a[:, 4]), list(range(7)))
        p[0][0, 0] = float("inf")
        with self.assertRaises(ValueError):
            self.d.results(self.rows, p, self.sizes, "joint")

    def test_fit_restore_and_reject_wrong_parent(self):
        t = self.t
        net, loss = self.fit.train(
            "local", self.rows, self.vis, t.full((2, 7, 6), 0.3), "cpu", epochs=2
        )
        self.assertEqual(len(loss), 2)
        file = Path(self.enterContext(tempfile.TemporaryDirectory())) / "head.pt"
        snapshot = {
            "format": self.fit.FORMAT,
            "kind": "local",
            "parent_sha256": "p",
            "recipe": {},
            "state": net.state_dict(),
        }
        t.save(snapshot, file)
        with self.assertRaises(ValueError):
            self.fit.restore(file, "q", {})
        loaded = self.fit.restore(file, "p", {})
        for a, b in zip(
            net(self.rows, self.vis), loaded(self.rows, self.vis), strict=True
        ):
            self.assertTrue(t.equal(a, b))
        snapshot["state"]["classes.weight"][0, 0] = float("nan")
        t.save(snapshot, file)
        with self.assertRaises(ValueError):
            self.fit.restore(file, "p", {})
