"""Contracts for VV Field's single-view residual confidence experiment."""

import unittest
from importlib.util import find_spec

import numpy as np


@unittest.skipUnless(find_spec("torch"), "Install field extra")
class Field51HeadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        from benchmarks import field51_head

        cls.torch, cls.head = torch, field51_head
        cls.addClassCleanup(torch.set_rng_state, torch.get_rng_state())
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        torch.random.default_generator.manual_seed(5101)

    def setUp(self):
        self.size = (100, 60)
        self.d = np.array(
            [[1, 0, 25, 30, 0, 0.6], [60, 10, 100, 40, 79, 0.2]], np.float32
        )
        self.ref = np.array(
            [
                [1, 0, 25, 30, 0, 0.75, 0.8],
                [1, 0, 25, 30, 9, 0.5, 0.8],
                [3, 0, 26, 30, 0, 0.5, 0.5],
                [60, 10, 100, 40, 79, 0.4, 0.5],
            ],
            np.float32,
        )

    def test_vote_support_competition_and_corner_errors(self):
        f = self.head.features
        d, ref = self.d.copy(), self.ref.copy()
        x = f(d, ref, self.size)
        np.testing.assert_array_equal(d, self.d)
        np.testing.assert_array_equal(ref, self.ref)
        self.assertEqual(x.shape, (2, self.head.WIDTH))
        self.assertEqual(x.dtype, np.float32)
        # Competitor at identical geometry has joint score 0.4, not a vote.
        np.testing.assert_allclose(x[:, 13], [1.2, 0])
        np.testing.assert_allclose(x[:, 24], np.log1p([2, 1]) / 2)
        shift = 8 * 0.25**2 / (0.25**2 + 0.6**2) / 24
        np.testing.assert_allclose(
            x[:, -4:], [[2 * shift, 0, shift, 0], [0, 0, 0, 0]], rtol=1e-6
        )
        np.testing.assert_allclose(x, f(d[::-1], ref[::-1], self.size)[::-1])
        np.testing.assert_array_equal(x[1], f(d, ref[3:], self.size)[1])

    def test_empty_reference_or_no_overlap(self):
        f = self.head.features
        self.assertEqual(f(self.d[:0], self.ref, self.size).shape, (0, self.head.WIDTH))
        no_boxes = f(self.d[:1], self.ref[:0], self.size)
        no_overlap = f(self.d[:1], self.ref[-1:], self.size)
        self.assertTrue(np.isfinite(no_boxes).all())
        np.testing.assert_array_equal(no_boxes, no_overlap)

    def test_reject_malformed_inputs(self):
        f = self.head.features
        for size in [[100], (100, -1), (100, np.nan)]:
            with self.assertRaises(ValueError):
                f(self.d, self.ref, size)
        for column, value in [(0, np.inf), (2, 1), (3, 61), (4, 80), (4, 1.5), (5, -1)]:
            bad = self.d.copy()
            bad[0, column] = value
            with self.assertRaises(ValueError):
                f(bad, self.ref, self.size)
        with self.assertRaises(ValueError):
            f(self.d, self.ref[:, :6], self.size)
        self.ref[1, 6] = np.nan
        with self.assertRaises(ValueError):
            f(self.d, self.ref, self.size)

    def test_identity_gradients_reload_and_shapes(self):
        torch = self.torch
        x = torch.from_numpy(self.head.features(self.d, self.ref, self.size))
        classes = torch.tensor([0, 79])
        scores = torch.tensor([0.6, 0.2])
        head = self.head.Head(x.shape[1])
        self.assertLess(sum(p.numel() for p in head.parameters()), 100_000)
        self.assertEqual(head(x[:0], classes[:0], scores[:0]).shape, (0,))
        self.assertEqual(head(x[:1], classes[:1], scores[:1]).shape, (1,))
        torch.testing.assert_close(head(x, classes, scores).sigmoid(), scores)
        self.assertTrue(
            torch.isfinite(head(x, classes, torch.tensor([1.0, 0.0]))).all()
        )
        with self.assertRaises(ValueError):
            head(x, classes, scores[:, None])
        # Equal initial scores should diverge when only the first is correct.
        scores = torch.full((2,), 0.2)
        optimizer = torch.optim.AdamW(head.parameters(), lr=0.005)
        for _ in range(16):
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                head(x, classes, scores), torch.tensor([1.0, 0.0])
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        out = head(x, classes, scores)
        self.assertGreater(float(out[0].detach()), float(out[1].detach()))
        copy = self.head.Head(x.shape[1])
        copy.load_state_dict(head.state_dict())
        torch.testing.assert_close(copy(x, classes, scores), out, rtol=0, atol=0)
