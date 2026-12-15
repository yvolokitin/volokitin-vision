"""Conservation, geometry and failure cases for the learned Field voting probe."""

import unittest
from importlib.util import find_spec

import numpy as np


@unittest.skipUnless(
    find_spec("torch") and find_spec("torchvision"), "Install field extra"
)
class FieldVoteTests(unittest.TestCase):
    def setUp(self):
        import torch

        from benchmarks import field_vote

        self.v = field_vote
        self.torch = torch
        self.head = field_vote.VoteHead().eval()
        self.rows = np.array(
            [
                [0, 0, 20, 20, 0, 0.8, 0.9],
                [1, 1, 21, 21, 0, 0.9, 0.7],
                [1, 1, 21, 21, 1, 0.7, 0.5],
            ],
            np.float32,
        )
        self.size = (40, 36)

    def test_initial_prediction_preserves_order_scores_and_boxes(self):
        raw = self.rows[::-1].copy()
        arms = self.v.variants(self.head, raw, self.size)
        np.testing.assert_array_equal(raw, self.rows[::-1])
        for r in arms.values():
            np.testing.assert_array_equal(r[:, :5], self.rows[:, :5])
            np.testing.assert_allclose(
                r[:, 5] * r[:, 6], self.rows[:, 5] * self.rows[:, 6], atol=1e-6
            )

    def test_empty_infinite_and_out_of_bounds(self):
        empty = self.v.variants(self.head, self.rows[:0], self.size)
        self.assertTrue(all(x.shape == (0, 7) for x in empty.values()))
        for value in (float("nan"), 41, -1):
            raw = self.rows.copy()
            raw[0, 2] = value
            with self.assertRaises(ValueError):
                self.v.inputs(raw, self.size)

    def test_one_score_scale_for_all_800_proposals(self):
        raw = np.repeat(self.rows[:1], 800, axis=0)
        raw[:, 5] = np.linspace(0.9, 0.01, len(raw))
        with self.torch.no_grad():
            self.head.layers[-1].bias[0] = -2.0
        out = self.v.variants(self.head, raw, self.size)
        p = raw[:, 5] * raw[:, 6]
        for arm in ("scores", "joint"):
            np.testing.assert_array_equal(out[arm][:, 6], 1)
            np.testing.assert_allclose(
                out[arm][:, 5], p / (p + np.exp(2) * (1 - p)), atol=1e-6
            )
        with self.assertRaisesRegex(ValueError, "800"):
            self.v.variants(self.head, np.vstack([raw, raw[:1]]), self.size)

    def test_neighbours_and_alternative_class_are_separate(self):
        _, all_features = self.v.inputs(self.rows, self.size)
        _, same = self.v.inputs(self.rows[:2], self.size)
        np.testing.assert_array_equal(all_features[:2, 20:], same[:, 20:])
        self.assertGreater(all_features[0, 18], 0)
        self.assertEqual(same[0, 18], 0)
        self.assertGreater(all_features[0, 32], 0)
        self.assertLess(all_features[1, 32], 0)

    def test_thresholds_and_crowds(self):
        truth = [
            {"category_id": 3, "bbox": [0, 0, 20, 20]},
            {"category_id": 8, "bbox": [0, 0, 21, 21], "iscrowd": 1},
        ]
        y = self.v.labels(self.rows, truth, [3, 8])
        self.assertEqual(y[0, 0], 1)
        self.assertEqual(y[2, 0], -1)
        np.testing.assert_allclose(y[1, 2:], -0.5)
        self.assertEqual(round(float(y[1, 0]), 2), 0.7)
        y = self.v.labels(self.rows, [], [3, 8])
        np.testing.assert_array_equal(y, 0)

    def test_geometry_is_bounded_and_score_arm_never_moves_boxes(self):
        with self.torch.no_grad():
            self.head.layers[-1].bias.copy_(
                self.torch.tensor([1.0, -50.0, 50.0, 50.0, -50.0])
            )
        out = self.v.variants(self.head, self.rows, self.size)
        np.testing.assert_array_equal(out["scores"][:, :5], self.rows[:, :5])
        np.testing.assert_array_equal(out["geometry"][:, 4:], self.rows[:, 4:])
        np.testing.assert_array_equal(out["joint"][:, :4], out["geometry"][:, :4])
        np.testing.assert_allclose(out["joint"][0, :4], [0, 6, 26, 14], atol=1e-5)
        self.assertTrue((out["joint"][:, 5] > self.rows[:, 5] * self.rows[:, 6]).all())

    def test_masked_targets_have_zero_gradient(self):
        x = self.torch.zeros(3, 5, requires_grad=True)
        y = self.torch.tensor(
            [[0.8, 1, 1, 1, 1, 1], [0.0, 0.0, 0, 0, 0, 0], [-1.0, 1.0, 1, 1, 1, 1]]
        )
        loss = self.v.objective(x, self.torch.full((3,), 0.5), y)
        loss.backward()
        self.assertLess(x.grad[0, 0], 0)
        self.assertGreater(x.grad[1, 0], 0)
        self.assertLess(x.grad[0, 1], 0)
        self.assertEqual(x.grad[1, 1:].abs().sum(), 0)
        self.assertEqual(x.grad[2].abs().sum(), 0)
