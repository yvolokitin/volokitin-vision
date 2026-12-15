"""Known-answer and gradient checks for the stride-4 Field proposal residual."""

import math
import unittest
from importlib.util import find_spec


@unittest.skipUnless(
    find_spec("torch") and find_spec("torchvision"), "Requires Field dependencies"
)
class FieldSeedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        from benchmarks import field_seed
        from volokitin_vision.detectors.field import decode

        cls.t = torch
        cls.seed = field_seed
        cls.decode = decode
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        self.enterContext(self.t.random.fork_rng(devices=[]))
        self.t.default_generator.manual_seed(7601)

    def maps(self):
        t = self.t
        return (
            t.randn(2, 48, 160, 160),
            t.randn(2, 80, 160, 160),
            t.randn(2, 5, 160, 160),
        )

    def rows(self):
        # The last two rows represent a zero candidate score and a masked
        # cell. Both must remain excluded when the residual is large.
        t = self.t
        q = t.tensor(
            [
                [
                    [1, 2, 11, 12, 0, 0.2, 0.6, 0.12],
                    [2, 3, 12, 13, 79, 0.6, 0.5, 0.075],
                    [5, 4, 10, 9, 3, 0.8, 0.25, 0.2],
                    [5, 4, 10, 9, 7, 0.4, 0.0, 0.0],
                    [6, 4, 16, 9, 9, 0.5, 0.8, -1.0],
                ]
            ]
        )
        detail = t.randn(1, 5, 60).half()
        detail[..., -3] = t.tensor([1.0, 0.25, 1.0, 1.0, 0.25])
        detail[..., -2] = q[..., 5]
        detail[..., -1] = q[..., 4]
        return q, detail

    def test_exact_p2_top_1600_decoder_for_portrait_landscape_and_single_cell(self):
        t, seed = self.t, self.seed
        f, cls, geo = self.maps()
        geo[0, :4, 0, 0] = t.tensor([-4, 8, -9, 12])
        geo[0, 4, 0, 0] = 30
        cls[0, 3, 0, 0] = 30
        for sizes in ([(640, 419), (351, 640)], [(640, 640), (1, 1)]):
            boxes, details = seed.extract(f, (cls, geo), sizes)
            oracle = self.decode.decode((cls, geo), sizes, 640, 0, 4, 24, 1600)
            self.assertTrue(t.equal(boxes, oracle))
            self.assertEqual(boxes.shape, (2, 1600, 8))
            self.assertEqual(details.shape, (2, 1600, 60))
            self.assertEqual(details.dtype, t.float16)
            self.assertTrue(t.equal(details[..., -1], boxes[..., 4].half()))
            self.assertTrue(t.equal(details[..., -2], boxes[..., 5].half()))
            self.assertTrue(
                t.equal(
                    seed.apply_rank(boxes, details, t.zeros_like(boxes[..., 5]), 1.0),
                    oracle,
                )
            )
        self.assertEqual((boxes[1, :, 7] > 0).sum().item(), 80)
        self.assertTrue((boxes[1, 80:, 7] == -1).all())

    def test_cell_identity_logit_neighbors_and_penalty_are_preserved(self):
        t, seed = self.t, self.seed
        f, cls, geo = self.maps()
        cls.fill_(-20)
        geo.zero_()
        # A second valid location one stride to the right of a peak.
        cls[:, 7, 0, 0] = 4.0
        cls[:, 9, 0, 1] = 3.0
        cls[:, 20, 1, 1] = 20.0  # outside both valid heights
        boxes, detail = seed.extract(f, (cls, geo), [(5, 1), (8, 4)])
        self.assertEqual(boxes[0, :2, 4].tolist(), [7, 9])
        self.assertEqual(detail[0, :2, 53].tolist(), [4.0, 3.0])
        self.assertTrue(t.equal(detail[0, :2, :48], f[0, :, 0, :2].T.half()))
        self.assertTrue(t.equal(detail[0, :2, 48:53], geo[0, :, 0, :2].T.half()))
        p = t.tensor([4.0, 3.0]).sigmoid() * 0.5
        self.assertEqual(detail[0, :2, 57].tolist(), [1.0, 0.25])
        self.assertTrue(t.equal(detail[0, :2, 54], p.half()))
        self.assertTrue(t.equal(detail[0, :2, 55], p[:1].expand(2).half()))
        self.assertTrue(t.equal(detail[0, :2, 56], (p.sum() / 9).expand(2).half()))
        t.testing.assert_close(boxes[0, :2, 7], p * t.tensor([1.0, 0.25]))

    def test_extract_rejects_bad_shapes_and_sizes_before_broadcast(self):
        f, cls, geo = self.maps()
        sizes = [(640, 419), (351, 640)]
        for inputs in (
            (f[:1], (cls, geo), sizes),
            (f, (cls[:, :79], geo), sizes),
            (f, (cls, geo[:, :4]), sizes),
            (f, (cls, geo), sizes[:1]),
            (f, (cls, geo), [(640, 0), sizes[1]]),
            (f, (cls, geo), [(640, 641), sizes[1]]),
        ):
            with self.assertRaises(ValueError):
                self.seed.extract(*inputs)

    def test_zero_blend_and_zero_model_keep_original_float_values(self):
        t, seed = self.t, self.seed
        q, d = self.rows()
        q[0, 0, 5] = 1.0e-10
        q[0, 1, 5] = 1.0
        d[..., -2] = q[..., 5]
        q[:, :3, 7] = q[:, :3, 5] * q[:, :3, 6] * d[:, :3, -3]
        # A dense sigmoid and a gathered sigmoid can differ by one ULP on
        # CPU. The stored rank, including that final bit, is authoritative.
        q[0, 2, 7] = t.nextafter(q[0, 2, 7], t.tensor(1.0))
        original = q.clone()
        self.assertTrue(t.equal(seed.apply_rank(q, d, t.randn(1, 5), 0), q))
        head = seed.Rank().eval()
        r = head(d)
        self.assertEqual(tuple(r.shape), (1, 5))
        self.assertEqual(r.count_nonzero().item(), 0)
        for alpha in seed.BLENDS:
            self.assertTrue(t.equal(seed.apply_rank(q, d, r, alpha), original))
        self.assertTrue(t.equal(q, original))

    def test_log_odds_adjustment_only_changes_valid_probabilities_and_ranks(self):
        t, seed = self.t, self.seed
        q, d = self.rows()
        original = q.clone()
        corrections = t.tensor([[math.log(2.0), -math.log(3.0), 0.0, 1000.0, -1000.0]])
        for a in (0.35, 0.75, 1.0):
            out = seed.apply_rank(q, d, corrections, a)
            self.assertTrue(t.equal(out[..., :5], original[..., :5]))
            self.assertTrue(t.equal(out[..., 6], original[..., 6]))
            self.assertTrue(t.equal(out[:, 2:], original[:, 2:]))
            p = original[0, :2, 5]
            odds = (a * corrections[0, :2]).exp()
            expected = p * odds / (1 - p + p * odds)
            t.testing.assert_close(out[0, :2, 5], expected)
            t.testing.assert_close(out[0, :2, 7], expected * t.tensor([0.6, 0.125]))
            self.assertTrue(t.equal(q, original))
        for alpha in (-1.0, 0.5, 2.0, float("nan")):
            with self.assertRaises(ValueError):
                seed.apply_rank(q, d, corrections, alpha)
        with self.assertRaises(ValueError):
            seed.apply_rank(q, d, corrections[:, :1], 1.0)
        with self.assertRaises(ValueError):
            seed.apply_rank(q, d[..., :-1], corrections, 1.0)

    def test_derivative_at_zero_uses_local_penalty_and_ignores_invalid_rows(self):
        t, seed = self.t, self.seed
        q, d = self.rows()
        residual = t.zeros(1, 5, requires_grad=True)
        out = seed.apply_rank(q, d, residual, 0.35)
        out[..., 7].sum().backward()
        p = q[..., 5]
        derivative = 0.35 * p * (1 - p) * q[..., 6] * d[..., -3]
        derivative[q[..., 7] <= 0] = 0
        t.testing.assert_close(residual.grad, derivative)

    def test_model_budget_zero_start_backward_and_learning(self):
        t, seed = self.t, self.seed
        q, d = self.rows()
        net = seed.Rank().eval()
        params = sum(w.numel() for w in net.parameters())
        self.assertEqual(params, 8161)
        self.assertEqual(params + 9_987_081, 9_995_242)
        self.assertLess(params + 9_987_081, 10_000_000)
        # Exact identity at initialization must not block training.
        opt = t.optim.AdamW(net.parameters(), lr=0.01)
        objective = t.tensor([1.0, 0.0, 1.0])
        losses = []
        for step in range(12):
            opt.zero_grad(set_to_none=True)
            residual = net(d)
            residual.retain_grad()
            adjusted = seed.apply_rank(q, d, residual, 0.75)
            weights = t.tensor([0.6, 0.125, 0.25])
            loss = t.nn.functional.binary_cross_entropy(
                adjusted[0, :3, 7] / weights, objective
            )
            loss.backward()
            losses.append(loss.item())
            self.assertTrue(t.isfinite(residual.grad).all())
            self.assertGreater(residual.grad[:, :3].abs().min().item(), 0.0)
            self.assertEqual(residual.grad[:, 3:].count_nonzero().item(), 0)
            if step == 0:
                self.assertGreater(net.net[-1].weight.grad.abs().max().item(), 0.0)
            if step == 1:
                for layer in (net.classes, net.net[0], net.net[3]):
                    grad = layer.weight.grad
                    self.assertTrue(t.isfinite(grad).all())
                    self.assertGreater(grad.abs().max().item(), 0.0)
            opt.step()
        self.assertLess(losses[-1], losses[0])
        idx = t.tensor([3, 1, 0, 4, 2])
        t.testing.assert_close(net(d[:, idx]), net(d)[:, idx])
