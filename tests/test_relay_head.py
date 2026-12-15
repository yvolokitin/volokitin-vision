"""Independent ridge, score masking, side geometry and gradient checks for VV Relay."""

import math
import unittest
from importlib.util import find_spec

import numpy as np


@unittest.skipUnless(find_spec("torch"), "Requires PyTorch")
class RelayHeadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        from benchmarks import relay_head

        cls.t = torch
        cls.relay = relay_head
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        cls.t.set_num_threads(cls.threads)

    def setUp(self):
        self.enterContext(self.t.random.fork_rng(devices=[]))
        self.t.random.default_generator.manual_seed(5133)

    def test_streaming_ridge_matches_augmented_least_squares(self):
        t = self.t
        model = self.relay.RelayHead(width=5, classes=3, inner=9)
        x = t.randn(7, 4, 5).transpose(0, 1)
        x[..., -1] = x[..., 0]  # exactly rank-deficient without the penalty
        y = x @ t.randn(5, 3) + t.tensor([11.0, -6.0, 3.0])
        a = x.double().reshape(-1, 5).numpy()
        b = y.double().reshape(-1, 3).numpy()
        strength = 1.75
        # Solve the rectangular augmented system independently of the Gram solve.
        design = np.column_stack((a, np.ones(len(a))))
        ridge = np.column_stack((np.eye(5) * math.sqrt(strength), np.zeros(5)))
        expected = np.linalg.lstsq(
            np.vstack((design, ridge)), np.vstack((b, np.zeros((5, 3)))), rcond=None
        )[0]
        x.requires_grad_()
        y.requires_grad_()
        model.fit_projection(zip(x.split(3), y.split(3), strict=True), penalty=strength)
        proj = model.projection
        np.testing.assert_allclose(
            proj.weight.detach().numpy(), expected[:-1].T, atol=1e-6
        )
        np.testing.assert_allclose(proj.bias.detach().numpy(), expected[-1], atol=1e-6)
        self.assertIsNone(x.grad)
        self.assertIsNone(y.grad)
        self.assertIsNone(proj.weight.grad)
        self.assertTrue(proj.weight.requires_grad)

    def test_ridge_keeps_intercept_and_rejects_bad_observations(self):
        t = self.t
        model = self.relay.RelayHead(width=3, classes=2)
        x = t.zeros(4, 3)
        y = t.tensor([[7.0, 3.0], [1.0, 4.0], [2.0, 3.0], [2.0, 6.0]])
        model.fit_projection([(x, y)], penalty=1e6)
        t.testing.assert_close(model.projection.bias, y.mean(0))
        self.assertFalse(model.projection.weight.any())
        for pairs, penalty in [
            ([], 0.1),
            ([(x[:0], y[:0])], 0.1),
            ([(x, y)], 0),
            ([(x, y)], -1),
            ([(x, y)], math.nan),
            ([(x, y)], math.inf),
            ([(x, y)], -math.inf),
            ([(x, y.double() * 1e40)], 0.1),  # finite but exceeds FP32
            ([(x, y[:3])], 0.1),
            ([(x[:, :2], y)], 0.1),
            ([(x, y[:, :1])], 0.1),
            ([(x + t.nan, y)], 0.1),
            ([(x, y + t.inf)], 0.1),
        ]:
            with self.assertRaises(ValueError):
                model.fit_projection(pairs, penalty)
        t.testing.assert_close(model.projection.bias, y.mean(0))

    def test_evidence_has_four_ordered_edge_distributions(self):
        t = self.t
        corners = t.zeros(2, 4, 33)
        for i, index in enumerate([0, 15, 16, 32]):
            corners[1, i, index] = 100
        boxes = t.tensor([[0.5, 0.25, 0.5, 0.25], [1.1, 0.5, 0.0, 0.0]])
        context = self.relay.evidence(corners.flatten(1), boxes)
        self.assertEqual(context.shape, (2, 44))
        self.assertTrue(t.isfinite(context).all())
        t.testing.assert_close(context[0, :24], t.full((24,), 4 / 33))
        t.testing.assert_close(context[0, 24:28], t.full((4,), 16 / 33))
        t.testing.assert_close(context[0, 28:32], t.full((4,), math.log(33)))
        t.testing.assert_close(context[0, 32:36], t.full((4,), 1 / 33))
        t.testing.assert_close(context[0, 36:40], boxes[0])
        t.testing.assert_close(context[0, 40:42], boxes[0, 2:].log() / 4)
        t.testing.assert_close(context[0, 42:44], t.tensor([0.5, 0.5]))
        t.testing.assert_close(context[1, 24:28], t.tensor([1.0, 1.0, 0.0, 0.0]))
        t.testing.assert_close(context[1, 32:36], t.tensor([0.0, 0.0, 1.0, 0.0]))
        t.testing.assert_close(context[1, 42:44], t.tensor([-1.0, 2.0]))

    def test_fresh_projection_and_cached_forward_equivalence(self):
        t = self.t
        model = self.relay.RelayHead().eval()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 119525)
        f, c, b = [t.rand(2, 300, n) for n in (192, 132, 4)]
        scores, boxes = model(f, c, b)
        self.assertEqual(scores.shape, (2, 300, 80))
        self.assertEqual(boxes.shape, (2, 300, 4))
        t.testing.assert_close(scores, model.projection(f))
        t.testing.assert_close(boxes, b)
        with t.no_grad():
            model.adjust.weight.normal_(0, 0.1)
            model.decide.weight.normal_(0, 0.1)
        order = t.randperm(300)[:80]
        full = model(f, c, b)
        context = self.relay.evidence(c, b)
        cached = model.decode(f[:1, order], context[:1, order], b[:1, order])
        for prediction, subset in zip(full, cached, strict=True):
            t.testing.assert_close(prediction[:1, order], subset)

    def test_independent_edge_corrections_never_invert_valid_boxes(self):
        t = self.t
        model = self.relay.RelayHead(width=2, classes=3, inner=4)
        f = t.rand(2, 2)
        b = t.tensor([[0.95, 0.13, 0.21, 0.4], [0.4, 0.5, 0.001, 0.92]])
        for offsets in ([1, 1, -1, -1], [-1, -1, 1, 1], [1, -1, 1, -1]):
            with t.no_grad():
                model.decide.bias.copy_(t.tensor([0.5, *(s * 100 for s in offsets)]))
            z, refined = model(f, t.zeros(2, 132), b)
            t.testing.assert_close(z, model.projection(f) + 0.5)
            wh = b[:, 2:]
            near = b[:, :2] - wh / 2 + wh * t.tensor(offsets[:2]) * 0.09
            far = b[:, :2] + wh / 2 + wh * t.tensor(offsets[2:]) * 0.09
            t.testing.assert_close(refined[:, :2] - refined[:, 2:] / 2, near)
            t.testing.assert_close(refined[:, :2] + refined[:, 2:] / 2, far)
            self.assertTrue((refined[:, 2:] > 0).all())

    def test_mask_turns_off_ground_truth_but_keeps_teacher_signal(self):
        t = self.t
        teacher = t.tensor([[[2.0, 1.0, -3.0, -6.0]]])
        boxes = t.tensor([[[0.5, 0.5, 0.25, 0.25]]])
        y = t.tensor([[[-1.0, 0.0, 0.0, 0.7, 0.0, 0.0, 0.0, 0.0, 0.0]]])
        z = teacher.clone().requires_grad_()
        b = boxes.clone().requires_grad_()
        self.relay.distill((z, b), teacher, boxes, y).backward()
        # At teacher equality only supervised BCE contributes. The crowd label
        # and a distant negative have zero gradient, a distant positive survives.
        expected = (teacher.sigmoid() - y[..., :4]) * 0.4
        expected[..., [0, 2]] = 0
        t.testing.assert_close(z.grad, expected)
        self.assertFalse(b.grad.any())
        z = (teacher + 0.1).requires_grad_()
        b = (boxes + 0.01).requires_grad_()
        y[..., :4] = -1
        self.relay.distill((z, b), teacher, boxes, y).backward()
        self.assertTrue((z.grad > 0).all())
        self.assertTrue((b.grad > 0).all())

    def test_box_supervision_uses_visible_edges_and_fractional_weight(self):
        t = self.t
        scores = t.zeros(1, 1, 2)
        boxes = t.tensor([[[0.95, 0.5, 0.4, 0.5]]])
        y = t.tensor([[[-1.0, -1.0, 0.75, 0.25, 1.0, 0.75, 1.0]]])

        def loss():
            return self.relay.distill((scores, boxes), scores, boxes, y).item()

        self.assertAlmostEqual(loss(), 0)
        y[..., 2] += 0.04
        self.assertAlmostEqual(loss(), 0.1 - 0.025 / 2, places=6)
        y[..., -1] = 0.25
        self.assertAlmostEqual(loss(), 0.25 * (0.1 - 0.025 / 2), places=6)
        y[..., -1] = 0
        self.assertEqual(loss(), 0)

    def test_gradients_reach_all_paths_after_zero_initialized_heads_update(self):
        t = self.t
        model = self.relay.RelayHead(width=8, classes=3, inner=12)
        f = t.randn(2, 9, 8)
        corners = t.randn(2, 9, 132)
        boxes = t.full((2, 9, 4), 0.4)
        teacher = t.randn(2, 9, 3)
        truth = t.zeros(2, 9, 8)
        truth[..., 0] = 0.7
        truth[..., -5:] = t.tensor([0.21, 0.18, 0.62, 0.63, 0.8])
        opt = t.optim.SGD(model.parameters(), lr=0.005)
        for step in (0, 1):
            opt.zero_grad(set_to_none=True)
            cost = self.relay.distill(model(f, corners, boxes), teacher, boxes, truth)
            self.assertTrue(t.isfinite(cost))
            cost.backward()
            for name, p in model.named_parameters():
                self.assertIsNotNone(p.grad, name)
                self.assertTrue(t.isfinite(p.grad).all(), name)
                blocked = step == 0 and name.startswith(("trunk.", "local."))
                self.assertEqual(bool(p.grad.abs().sum()), not blocked, name)
            opt.step()

    def test_teacher_and_ground_truth_are_detached(self):
        t = self.t
        scores = t.randn(2, 5, 3, requires_grad=True)
        student = t.full((2, 5, 4), 0.41, requires_grad=True)
        teacher = t.randn(2, 5, 3, requires_grad=True)
        boxes = t.full_like(student, 0.4, requires_grad=True)
        target = t.rand(2, 5, 8, requires_grad=True)
        self.relay.distill((scores, student), teacher, boxes, target).backward()
        for value in (scores, student):
            self.assertTrue(value.grad.abs().sum() > 0)
        for fixed in (teacher, boxes, target):
            self.assertIsNone(fixed.grad)

    def test_distillation_matches_finite_differences(self):
        t = self.t
        teacher = t.tensor([[1.0, 0.2, -5.0]], dtype=t.float64)
        boxes = t.tensor([[0.4, 0.52, 0.3, 0.21]], dtype=t.float64)
        truth = t.tensor([[0.6, -1, 0, 0.27, 0.42, 0.55, 0.63, 0.6]], dtype=t.float64)
        z = (teacher + 0.16).requires_grad_()
        b = (boxes + 0.007).requires_grad_()

        def loss(scores, student):
            return self.relay.distill((scores, student), teacher, boxes, truth)

        self.assertTrue(t.autograd.gradcheck(loss, (z, b)))
