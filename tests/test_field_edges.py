"""Warm-start, geometry, feature-selection and split checks for VV Field edges."""

import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np


@unittest.skipUnless(
    find_spec("torch") and find_spec("torchvision"), "Requires Field extra"
)
class EdgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        from benchmarks import field_edges as edge
        from benchmarks import field_edges_cache as cache
        from benchmarks import field_edges_lab as lab

        cls.torch, cls.edge, cls.cache, cls.lab = torch, edge, cache, lab
        cls.addClassCleanup(torch.set_rng_state, torch.get_rng_state())
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        torch.default_generator.manual_seed(31)

    def test_exact_identity_and_gradient(self):
        for arm, params in (("dfl", 22032), ("scalar", 1296)):
            net = self.edge.Corrections(arm)
            self.assertEqual(sum(p.numel() for p in net.parameters()), params)
            for i, width in enumerate(self.cache.WIDTHS):
                f = self.torch.randn(1, width, 4, 5)
                z = self.torch.randn(1, 5, 4, 5)
                out = net(i, f, z)
                self.assertTrue(self.torch.equal(out, z))
                out[:, 0].sum().backward()
                grad = net.levels[i].weight.grad
                self.assertTrue(grad.abs().sum() > 0)
                self.assertTrue(grad.isfinite().all())

    def test_residuals_have_independent_signs_and_keep_valid_extent(self):
        t = self.torch
        z = t.tensor([[0.3, -0.1, 0.07, -0.24, 0.8]])
        delta = t.tensor([[0.48, -0.2, -0.48, 0.3]])
        base = self.edge.corners(z)
        expected = base + (base[:, 2:] - base[:, :2]).repeat(1, 2) * delta
        out = self.edge.apply_offsets(z, delta)
        rect = self.edge.corners(out)
        t.testing.assert_close(rect, expected)
        self.assertTrue((rect[:, 2:] > rect[:, :2]).all())
        self.assertTrue(t.equal(out[:, 4], z[:, 4]))

    def test_dfl_weights_nonuniform_bins_and_clamped_boundaries(self):
        t = self.torch
        logits = t.zeros(1, 68, requires_grad=True)
        desired = t.tensor([[-2.0, 0.0, 0.04, 2.0]])
        self.edge.dfl(logits, desired).sum().backward()
        encoded = 1 / 17 - logits.grad.view(4, 17)
        expected = t.zeros_like(encoded)
        expected[0, 0] = expected[1, 8] = expected[3, 16] = 1
        expected[2, 10] = 0.4
        expected[2, 11] = 0.6
        t.testing.assert_close(encoded, expected)

    def test_redistribution_keeps_images_separate_and_can_span_levels(self):
        rows = self.torch.zeros(3, 15)
        rows[:, 0] = self.torch.tensor([1, 2, 1])
        rows[:, 2] = 1
        rows[:, 7] = 1
        rows[0, 9] = 8
        rows[1, 9] = 2
        w = self.lab.masses(rows)
        self.assertAlmostEqual(float(w[0] + w[2]), 2.0, places=5)
        self.assertLess(float(w[0]), float(w[2]))
        self.assertAlmostEqual(float(w[1]), 1.0, places=5)

    def test_split_excludes_all_held_images_and_demo_ids(self):
        data = {"images": [{"id": k} for k in range(1000)]}
        seen = self.cache.selection(data, range(40), count=512)
        self.assertEqual(len(set(seen)), 512)
        self.assertFalse(set(seen) & (set(range(40)) | self.cache.split.DEMO_IDS))
        self.assertEqual(seen, self.cache.selection(data, range(40), count=512))

    def test_cached_rows_reproduce_dense_inputs_in_correct_image_and_level(self):
        t = self.torch
        net = self.edge.multi.Wide(("person", "car")).eval()
        rng = np.random.default_rng(42)
        pixels = rng.integers(0, 256, (2, 64, 64, 3), dtype=np.uint8)
        cells = sum((64 // s) ** 2 for s in net.steps)
        y = np.zeros((2, 8, cells), np.float32)
        start = 0
        for s in net.steps:
            n = (64 // s) ** 2
            y[0, 6, start + n - 1] = 1.0
            y[1, 6, start] = 1.0
            y[1, 0, start] = 1.0
            start += n
        with t.inference_mode():
            cache = list(self.cache.gather(net, pixels, y, [12, 31]))
            outputs = net(t.from_numpy(pixels).permute(0, 3, 1, 2))
            for (cls, z), rows in zip(outputs, cache, strict=True):
                np.testing.assert_equal(rows[:, 0], [12, 31])
                np.testing.assert_allclose(
                    rows[:2, 9:14],
                    t.stack([z[0, :, -1, -1], z[1, :, 0, 0]]).numpy(),
                    atol=1e-6,
                )
                np.testing.assert_allclose(
                    rows[:2, 14],
                    [cls[0, 0, -1, -1].item(), cls[1, 1, 0, 0].item()],
                    atol=1e-6,
                )

    def test_head_round_trip_and_parent_mismatch(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            parent = folder / "parent.pt"
            parent.write_bytes(b"parent only")
            (folder / "manifest.json").write_text("{}")
            args = SimpleNamespace(
                root=folder, cache=folder, output=folder / "fit", parent=parent
            )
            t = self.torch
            gt = self.edge.corners(t.ones(5, 4) * 0.1)
            samples = [
                (t.rand(5, c), t.zeros(5, 4), gt, t.ones(5)) for c in self.cache.WIDTHS
            ]
            lab = self.lab
            with (
                patch.object(lab.cache, "training_data", return_value=({}, [])),
                patch.object(lab.cache, "selection", return_value=[123]),
                patch.object(lab, "tensors", return_value=samples),
                patch.object(lab, "EPOCHS", 2),
            ):
                lab.fit(args)
            for name in self.edge.ARMS:
                m = lab.load_branch(args.output, name, lab.sha(parent), "cpu")
                self.assertFalse(m.training)
                self.assertGreater(float(m.levels[0].weight.detach().abs().sum()), 0)
                with self.assertRaisesRegex(ValueError, "parent"):
                    lab.load_branch(args.output, name, "bad-hash", "cpu")
                (args.output / f"{name}.pt").write_bytes(b"tampered")
                with self.assertRaisesRegex(ValueError, "digest"):
                    lab.load_branch(args.output, name, lab.sha(parent), "cpu")

    def test_gate_requires_improved_localization_and_ap(self):
        base = {"AP": 40.0, "AP75": 44.0}
        self.assertTrue(self.lab.gate(base, {"AP": 40.25, "AP75": 44.01})["go"])
        self.assertFalse(self.lab.gate(base, {"AP": 40.19, "AP75": 45.0})["go"])
        self.assertFalse(self.lab.gate(base, {"AP": 40.25, "AP75": 44.0})["go"])
