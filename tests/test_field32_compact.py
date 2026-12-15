"""Independent CPU checks for packed labels, ranking and late COCO updates."""

import random
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from benchmarks import field32_all


class FinishTests(unittest.TestCase):
    def test_exact_last_steps_for_both_streams_and_resume(self):
        frames = [SimpleNamespace(name=i, boxes=[(1, None)]) for i in range(13)]

        def replay(finish, start=0):
            args = SimpleNamespace(
                steps=5, workers=1, side=128, seed=3, finish=finish, coco_crops="paired"
            )

            def sample(f, size, rng, fn, policy):
                return f.name, policy, rng.random()

            with patch.object(field32_all, "augment", sample):
                return list(field32_all.batches(args, {"coco80": frames}, None, start))

        ordinary = replay(0)
        for batch in ordinary:
            self.assertCountEqual(
                [p for _, p, _ in batch], ["visible"] * 5 + ["whole"] * 5
            )
        for n in (1, 2, 5):
            actual = replay(n)
            self.assertEqual(actual[:-n], ordinary[:-n])
            self.assertEqual(actual[3:], replay(n, start=3))
            for step in range(5 - n, 5):
                self.assertEqual([p for _, p, _ in actual[step]], ["finish"] * 10)
                self.assertEqual(
                    [k for k, _, _ in actual[step]], [k for k, _, _ in ordinary[step]]
                )

    def test_finish_is_a_nearly_full_view_without_colour_jitter(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "constant.png"
            color = (32, 97, 209)
            Image.new("RGB", (192, 96), color).save(path)
            frame = SimpleNamespace(
                path=path, boxes=[(80, (0, 0, 192, 96))], ignored=[]
            )
            for seed in range(10):
                rgb, (boxes, _, _, _, valid) = field32_all.augment(
                    frame, 128, random.Random(seed), lambda *x: x, policy="finish"
                )
                np.testing.assert_array_equal(boxes[0], [79, *valid])
                x, y, r, b = valid.astype(int)
                self.assertGreaterEqual(r - x, round(128 * 2**-0.15))
                self.assertLessEqual(r - x, 128)
                self.assertLessEqual(abs(2 * (b - y) - (r - x)), 1)
                self.assertTrue((rgb[y:b, x:r] == color).all())


@unittest.skipUnless(
    find_spec("torch") and find_spec("torchvision"), "Install field extra"
)
class CompactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        from volokitin_vision.detectors.field import multi, train

        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        cls.addClassCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.set_num_threads(1)
        torch.random.default_generator.manual_seed(42)
        cls.torch, cls.multi, cls.train = torch, multi, train

    def labels(self, model, compact):
        # A filtered row leaves a gap. Two distinct objects of class zero
        # occupy overlapping bands, and the final duplicate loses every tie.
        data = np.array(
            [
                [6, 8, 2, 9, 31],
                [0, 16, 14, 52, 50],
                [0, 122, 15, 212, 105],
                [79, 14, 12, 206, 204],
                [4, 14, 12, 206, 204],
            ],
            np.float32,
        )
        y = self.multi.encoder(model, compact=compact)(
            data, [(24, 24, 60, 60)], 224, 80, (8, 10, 219, 218)
        )
        return self.torch.from_numpy(y).unsqueeze(0)

    def test_mismatched_target_packing_cannot_change_the_training_class(self):
        torch = self.torch
        out = [(torch.zeros(1, 80, 1, 2), torch.zeros(1, 5, 1, 2))]
        for compact, shape in (
            (True, (1, 86, 2)),
            (False, (1, 8, 2)),
            (True, (1, 8, 1)),
            (False, (2, 86, 2)),
        ):
            with (
                self.subTest(compact=compact, shape=shape),
                self.assertRaisesRegex(ValueError, "target shape"),
            ):
                self.multi.loss(out, torch.zeros(shape), 1.0, compact=compact)

    def test_bad_labels_are_rejected_before_target_encoding(self):
        for compact in (True, False):
            for idx in (-1, 80, 1.5, np.nan, np.inf):
                with self.subTest(compact=compact, label=idx):
                    boxes = np.array([[idx, 10, 10, 50, 50]], np.float32)
                    with self.assertRaisesRegex(ValueError, "class indices"):
                        self.multi.targets(
                            boxes, (), 64, 80, (0, 0, 64, 64), compact=compact
                        )

    def test_bit_exact_loss_and_gradients_on_both_networks(self):
        torch = self.torch
        for kind in (self.multi.Multi, self.multi.Wide):
            with self.subTest(model=kind.__name__):
                model = kind([str(i) for i in range(80)]).train()
                dense, packed = [self.labels(model, flag) for flag in (False, True)]
                torch.testing.assert_close(
                    dense[:, -6:], packed[:, -6:], rtol=0, atol=0
                )
                out = model(torch.randint(256, (1, 3, 224, 224), dtype=torch.uint8))
                params = tuple(model.parameters()) + tuple(
                    p for level in out for p in level
                )
                old = self.multi.loss(out, dense, 1.0)
                new = self.multi.loss(out, packed, 1.0, compact=True)
                self.assertTrue(torch.equal(old, new))
                left = torch.autograd.grad(old, params, retain_graph=True)
                right = torch.autograd.grad(new, params)
                for a, b in zip(left, right, strict=True):
                    self.assertTrue(torch.equal(a, b))

    def test_mass_is_conserved_per_object_per_image_across_levels(self):
        torch = self.torch
        target = self.labels(self.multi.Wide, True).repeat(2, 1, 1)
        ids, mass = target[:, 1].long(), target[:, -2]
        self.assertEqual(set(ids.unique().tolist()), {0, 2, 3, 4})
        sizes = [(224 // s) ** 2 for s in (4, 8, 16, 32)]
        for k, levels in ((2, [0, 1]), (3, [1, 2]), (4, [2, 3])):
            found = [i for i, t in enumerate(ids[0].split(sizes)) if (t == k).any()]
            self.assertEqual(found, levels)
        quality = torch.rand_like(mass)
        confidence = torch.rand_like(mass)
        quality[1] = 0
        confidence[1] = 0
        for mix in (0.0, 0.6, 1.0):
            result = self.multi.redistribute(mass, ids, quality, confidence, mix)
            self.assertTrue(torch.equal(result[ids == 0], mass[ids == 0]))
            for row in (0, 1):
                for obj in (2, 3, 4):
                    key = (row, ids[row] == obj)
                    m = mass[key].double()
                    w = (
                        m
                        * quality[key].double().clamp(min=0.05) ** 4
                        * confidence[key].double().clamp(min=0.01) ** 0.5
                    )
                    expected = (1 - mix) * m + mix * m.sum() * w / w.sum()
                    torch.testing.assert_close(
                        result[key].double(), expected, rtol=2e-6, atol=1e-9
                    )
                    torch.testing.assert_close(result[key].sum(), mass[key].sum())

    def test_ranking_uses_detached_iou_and_correct_class_probability(self):
        torch = self.torch
        packed = torch.zeros(1, 8, 5)
        packed[0, 0, :3] = 1
        packed[0, 1] = torch.tensor([1, 1, 1, 2, 2])
        packed[0, -2:] = 1
        probs = torch.tensor(
            [[0.99, 0.02, 0.92, 0.16, 0.64], [0.04, 0.81, 0.001, 0.91, 0.11]]
        )
        scores = probs.logit().reshape(1, 2, 1, 5).requires_grad_()
        # Squares of side six shifted by 0, 2 or 8 give IoU 1, 1/2 and 0.
        geom = torch.zeros(1, 5, 1, 5)
        geom[0, 0, 0] = torch.tensor([0, 2, 8, 0, 0])
        geom.requires_grad_()
        out = [(scores, geom)]
        ranked = self.multi.loss(out, packed, 1.0, compact=True, rank_mix=0.7)
        dense = packed.clone()
        dense[0, :2] = torch.tensor([[0, 0, 0, 1, 1], [1, 1, 1, 0, 0]])
        prior = torch.tensor([0.2, 0.9 * 0.5**4, 0.1 * 0.05**4, 0.4, 0.8])
        for group in (slice(3), slice(3, 5)):
            dense[0, -2, group] = 0.3 + 0.7 * prior[group] / prior[group].mean()
        expected = self.multi.loss(out, dense, 1.0)
        torch.testing.assert_close(ranked, expected)
        gradients = [
            torch.autograd.grad(loss, (scores, geom)) for loss in (expected, ranked)
        ]
        torch.testing.assert_close(*gradients)

    def test_empty_foreground_preserves_negatives_and_honours_ignore(self):
        torch = self.torch
        scores = torch.zeros(1, 2, 1, 2, requires_grad=True)
        geom = torch.zeros(1, 5, 1, 2, requires_grad=True)
        out = [(scores, geom)]
        empty = torch.zeros(1, 8, 2)
        empty[0, -1, 0] = 1
        loss = self.multi.loss(out, empty, 1.0, compact=True, rank_mix=1.0)
        self.assertAlmostEqual(loss.item(), 0.5 * np.log(2))
        loss.backward()
        self.assertEqual(geom.grad.count_nonzero(), 0)
        self.assertTrue((scores.grad[..., 0] > 0).all())
        self.assertEqual(scores.grad[..., 1].count_nonzero(), 0)
        ignored = self.multi.loss(out, empty * 0, 1.0, compact=True, rank_mix=1.0)
        self.assertEqual(ignored.item(), 0)
        for grad in torch.autograd.grad(ignored, (scores, geom)):
            self.assertEqual(grad.count_nonzero(), 0)
        for mix, packed in (
            (0.1, False),
            (-0.01, True),
            (1.01, True),
            (float("nan"), True),
        ):
            with self.assertRaises(ValueError):
                self.multi.loss(out, empty, 1.0, compact=packed, rank_mix=mix)

    def test_cpu_bfloat16_update_keeps_float32_weights(self):
        torch = self.torch
        model = self.multi.Wide(["box"]).train().requires_grad_(False)
        head = model.heads[-1].requires_grad_(True)
        opt = torch.optim.AdamW(head.parameters(), lr=0.001, foreach=False)
        y = self.multi.encoder(model, compact=True)(
            np.array([[0, 1, 2, 190, 191]], np.float32), (), 192, 1, (0, 0, 192, 192)
        )
        rgb = np.random.default_rng(42).integers(
            256, size=(192, 192, 3), dtype=np.uint8
        )
        observed = []
        before = head.detect[-1].bias.detach().clone()
        with head.register_forward_hook(
            lambda m, x, out: observed.append(out[0].dtype)
        ):
            loss = self.train.update(
                model, [(rgb, y)], opt, compact=True, bf16=True, rank_mix=0.5
            )
        self.assertTrue(np.isfinite(loss))
        self.assertEqual(observed, [torch.bfloat16])
        self.assertTrue(all(p.dtype == torch.float32 for p in model.parameters()))
        self.assertFalse(torch.equal(before, head.detect[-1].bias))
