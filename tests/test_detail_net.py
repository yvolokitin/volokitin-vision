"""CPU checks for the experimental detector, using no external data or weights."""

import importlib.util
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

if importlib.util.find_spec("torch") is not None:
    import torch

    from volokitin_vision.detectors.detail_net import DetailNet
else:
    torch = None


@unittest.skipIf(torch is None, "Experimental detector requires PyTorch")
class DetailNetTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(8)
        self.model = DetailNet((7, 42), tile_size=32, width=8)
        self.image = torch.randint(0, 256, (3, 37, 65), dtype=torch.uint8)

    def test_sparse_classes_and_full_backward(self):
        result = self.model(self.image, selected=[0, 5])
        self.assertEqual(result.logits.shape, (2, 5, 9))
        # Two classes may occupy the same cell. The last column is one pixel wide.
        targets = [(7, 1, 1, 6, 7), (42, 0, 1, 6, 6), (42, 64, 32, 65, 37)]
        losses = self.model.loss(result, targets)
        expected = torch.tensor([1., 0., 0., 0., 0., 1.])
        self.assertTrue(torch.allclose(losses["route"],
                        torch.nn.functional.binary_cross_entropy_with_logits(
                            result.route_logits, expected)))
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.002)
        before = self.model.head.weight.detach().clone()
        losses["total"].backward()
        for name, parameter in self.model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(parameter.grad.isfinite().all(), name)
            self.assertGreater(float(parameter.grad.abs().max()), 0., name)
        optimizer.step()
        self.assertFalse(torch.equal(before, self.model.head.weight))

    def test_negative_frame_and_external_route_supervision(self):
        result = self.model(self.image, budget=0)
        empty = self.model.loss(result, [])
        self.assertEqual(empty["size"].item(), 0)
        self.assertEqual(empty["offset"].item(), 0)
        self.assertTrue(empty["total"].isfinite())
        soft = [0., 0.3, 0.1, 0.2, 0., 0.9]
        custom = self.model.loss(result, [], soft)
        custom["total"].backward()
        self.assertIsNone(self.model.detail[0].weight.grad)
        self.assertGreater(self.model.router.weight.grad.abs().max().item(), 0.)
        expected = torch.nn.functional.binary_cross_entropy_with_logits(
            result.route_logits, torch.tensor(soft))
        torch.testing.assert_close(custom["route"], expected)

    def test_only_selected_cores_use_refinement(self):
        calls = []
        hook = self.model.detail.register_forward_hook(
            lambda module, inputs, outputs: calls.append(inputs[0].shape[-2:]))
        self.addCleanup(hook.remove)
        coarse = self.model(self.image, budget=0)
        self.assertEqual(calls, [])
        fine = self.model(self.image, selected=[1])
        self.assertEqual(calls, [(64, 64)])  # core plus halo
        self.assertEqual(fine.selected, (1,))
        changed = (coarse.logits - fine.logits).abs().amax(dim=0) > 0
        expected = torch.zeros((5, 9), dtype=torch.bool)
        expected[:4, 4:8] = True
        self.assertTrue(torch.equal(changed, expected))
        torch.testing.assert_close(coarse.route_logits, fine.route_logits)

    def test_halo_and_global_context_match_a_single_patch(self):
        other = DetailNet((7, 42), tile_size=128, width=8)
        other.load_state_dict(self.model.state_dict())
        for budget in (0, 6):
            with self.subTest(budget=budget):
                multi = self.model(self.image, budget=budget)
                single = other(self.image.float() / 255, budget=int(budget > 0))
                for key in ("logits", "offsets", "log_sizes"):
                    torch.testing.assert_close(getattr(multi, key), getattr(single, key),
                                               atol=1e-6, rtol=1e-5)

    def test_exact_decode_and_encode_at_partial_cell(self):
        with torch.no_grad():
            pred = self.model(self.image, budget=0)
            pred.logits.fill_(-20)
            pred.logits[1, 4, 8] = 4
            pred.offsets[1, :, 4, 8] = .5
            pred.log_sizes[1, :, 4, 8] = torch.tensor([math.log(1 / 8), math.log(5 / 8)])
            detections = self.model.decode(pred)
            self.assertEqual(len(detections), 1)
            self.assertEqual(detections[0]["category_id"], 42)
            for actual, expected in zip(detections[0]["xyxy"], (64, 32, 65, 37)):
                self.assertAlmostEqual(actual, expected, places=5)
            losses = self.model.loss(pred, [(42, 64, 32, 65, 37)])
            self.assertEqual(float(losses["offset"] + losses["size"]), 0)
            pred.log_sizes[1, :, 4, 8] = 10
            self.assertEqual(self.model.decode(pred)[0]["xyxy"], (0, 0, 65, 37))
            self.assertEqual(self.model.decode(pred, limit=0), [])

    def test_routing_order_caps_and_ties(self):
        scores = torch.tensor([.1, .2, .9, .8, .2, .2])
        score_field = scores.reshape(2, 3).repeat_interleave(4, dim=0).repeat_interleave(4, dim=1)
        hook = self.model.router.register_forward_hook(
            lambda module, inputs, outputs: score_field[None, None, :5, :9])
        self.addCleanup(hook.remove)
        result = self.model(self.image)
        self.assertEqual(result.selected, (2, 3))
        self.assertEqual(self.model(self.image, budget=4).selected, (2, 3, 1, 4))
        self.assertEqual(self.model(self.image, selected=[]).selected, ())

    def test_checkpoint_roundtrip(self):
        before = self.model(self.image, budget=2)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "detector.pt"
            self.model.save(path)
            with self.assertRaises(FileExistsError):
                self.model.save(path)
            loaded = DetailNet.load(path)
            self.assertFalse(loaded.training)
            self.assertEqual(loaded.category_ids, (7, 42))
            after = loaded(self.image, budget=2)
            self.assertEqual(before.selected, after.selected)
            for key in ("logits", "offsets", "log_sizes", "route_logits"):
                self.assertTrue(torch.equal(getattr(before, key), getattr(after, key)))
            self.assertEqual(self.model.decode(before, 0.), loaded.decode(after, 0.))
            path = Path(tmp) / "bad.pt"
            torch.save({"format": "foreign"}, path)
            with self.assertRaises(ValueError):
                DetailNet.load(path)

    def test_tiny_frame_and_mixed_class_candidates(self):
        with torch.no_grad():
            pred = self.model(torch.zeros(3, 1, 1), budget=1)
            pred.logits.fill_(4.)
            pred.offsets.fill_(.5)
            pred.log_sizes.fill_(0.)
            pred.log_sizes[1, 0] = math.log(.5 / 8)
            boxes = self.model.decode(pred)
            self.assertEqual([x["category_id"] for x in boxes], [7, 42])
            self.assertEqual(boxes[0]["xyxy"], (0, 0, 1, 1))
            self.assertAlmostEqual(boxes[1]["xyxy"][0], .25)
            self.assertEqual(self.model.decode(pred, threshold=1.), [])

    def test_reject_invalid_geometry_or_ambiguous_labels(self):
        for value in (float("nan"), -1., 255.):
            with self.assertRaises(ValueError):
                self.model(torch.full((3, 1, 1), value))
        for kwargs in ({"tile_size": 30}, {"category_ids": (7, 7)}, {"width": 0}):
            with self.assertRaises(ValueError):
                DetailNet(**kwargs)
        for kwargs in ({"budget": -1}, {"budget": True}, {"budget": 7}, {"selected": [6]},
                       {"selected": [1, 1]}, {"selected": [], "budget": 2}):
            with self.assertRaises(ValueError):
                self.model(self.image, **kwargs)
        result = self.model(self.image)
        for targets in ([(1, 1, 2, 3, 4)], [(7, 1, 2, 66, 4)], [(7, -1, 2, 3, 4)],
                        [(7, 1, 2, 3, 4), (7, 2, 3, 5, 5)]):
            with self.assertRaises(ValueError):
                self.model.loss(result, targets)
        for routes in ([1], [float("nan")] * 6, [1.01] * 6):
            with self.assertRaises(ValueError):
                self.model.loss(result, [], route_targets=routes)

    def test_finite_regression_and_nonempty_hard_background(self):
        pred = self.model(self.image)
        a = self.model.loss(pred, [])["total"]
        b = self.model.loss(pred, [], hard_negatives=3)["total"]
        self.assertGreater(b.item(), a.item())
        with torch.no_grad():
            pred.log_sizes[0, 0, 0, 0] = float("nan")
            with self.assertRaisesRegex(ValueError, "Nonfinite"):
                self.model.decode(pred)

    def test_native_model_and_preserved_dtype(self):
        from PIL import Image
        from volokitin_vision.detectors.detail import DetailDetector

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "detail.pt"
            model = DetailNet((7, 42), tile_size=32, width=8, category_names=("actor", "car"))
            model.double().save(path)
            detector = DetailDetector(path)
            self.assertEqual(detector.dtype, "torch.float64")
            output = detector.predict(Image.new("RGB", (65, 37)), classes=["actor"], score=0)
            self.assertEqual(output.stats["windows"], [(0, 0, 65, 37)])
            self.assertEqual(output.stats["internal_tiles"], 6)
            self.assertEqual(len(output.stats["refined"]), 2)
            self.assertTrue(output.detections)
            self.assertEqual({d.category_id for d in output.detections}, {7})
