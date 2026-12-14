"""Known-answer coverage, isolated CPU predictor and reproducible trial order."""

import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from PIL import Image

from volokitin_vision import load_model


@unittest.skipUnless(
    find_spec("torch") and find_spec("torchvision"), "Install field extra"
)
class GroupedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        from volokitin_vision.detectors.field import grouped

        cls.torch = torch
        cls.grouped = grouped
        cls.threads = torch.get_num_threads()
        cls.rng = torch.get_rng_state()
        torch.set_num_threads(1)
        torch.random.default_generator.manual_seed(42)

    @classmethod
    def tearDownClass(cls):
        cls.torch.set_rng_state(cls.rng)
        cls.torch.set_num_threads(cls.threads)

    def test_exact_grid_and_memory_bounds(self):
        for size in [
            (1, 1),
            (3, 1500),
            (640, 640),
            (1281, 639),
            (2000, 1500),
            (3840, 2160),
            (7680, 4320),
        ]:
            w, h = size
            expected = sorted(
                (x, y, min(w - x, 640), min(h - y, 640))
                for y in range(0, h, 640)
                for x in range(0, w, 640)
            )
            plan = self.grouped.layout(size)
            self.assertEqual(
                expected,
                sorted(
                    (r.x + x, r.y + y, a, b) for r in plan for x, y, a, b in r.cells()
                ),
            )
            self.assertTrue(all(g.pixels <= 2048 * 1216 for g in plan))
            self.assertTrue(all(not v % 32 for g in plan for v in g.shape))
            self.assertLessEqual(sum(g.pixels for g in plan), len(expected) * 768**2)

    def test_pointwise_detector_preserves_raw_proposals(self):
        rt = self.grouped
        torch = self.torch

        class Local(rt.Multi):
            """No spatial context, so scores and boxes must agree within float tolerance."""

            def __init__(self):
                torch.nn.Module.__init__(self)
                self.w = torch.nn.Parameter(torch.tensor(1.0))

            def forward(self, x):
                levels = []
                for step in rt.STEPS:
                    f = x[:, :, ::step, ::step].float() / 32 - 3
                    levels.append(
                        (f[:, :2], torch.cat((f[:, :2] / 6, f[:, :2] / 5, f[:, 2:]), 1))
                    )
                return levels

        model = Local().eval()
        rng = np.random.default_rng(42)
        for size in [(1, 1), (639, 641), (2000, 1500), (1377, 956)]:
            w, h = size
            image = Image.fromarray(rng.integers(256, size=(h, w, 3), dtype=np.uint8))
            baseline = rt.decode.proposals(model, image)
            optimized = rt.compact(model, image)
            np.testing.assert_allclose(baseline, optimized, atol=2e-6, rtol=2e-6)

    def test_fold_is_a_copy_for_inference_only(self):
        torch = self.torch
        m = self.grouped.Multi(["a", "b"]).eval().to(memory_format=torch.channels_last)
        n = self.grouped.folded(m)
        self.assertEqual(
            sum(isinstance(a, torch.nn.BatchNorm2d) for a in m.modules()), 65
        )
        self.assertFalse(any(isinstance(a, torch.nn.BatchNorm2d) for a in n.modules()))
        self.assertTrue(any(p.requires_grad for p in m.parameters()))
        self.assertFalse(any(p.requires_grad for p in n.parameters()))
        with torch.inference_mode():
            x = torch.randint(256, (1, 128, 160, 3), dtype=torch.uint8).permute(
                0, 3, 1, 2
            )
            for first, last in zip(m(x), n(x), strict=True):
                for a, b in zip(first, last, strict=True):
                    torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-5)
        with self.assertRaises(ValueError):
            self.grouped.folded(m.train())
        with self.assertRaises(ValueError):
            self.grouped.folded(torch.nn.Identity().eval())

    def test_reject_other_recipes_and_devices(self):
        with self.assertRaises(ValueError):
            self.grouped.GroupedCPU(SimpleNamespace(device="cuda"))
        for views in ([(1.0, 1)], [(0.75, 0)], [(1.0, 0), (1.2, 0)]):
            recipe = {
                "views": views,
                "quality": 1.0,
                "vote": 0.65,
                "power": 3.0,
                "iou": 0.59,
            }
            with self.assertRaises(ValueError):
                self.grouped.GroupedCPU(SimpleNamespace(device="cpu", recipe=recipe))

    def test_public_predictor_retains_categories_and_original_model(self):
        from volokitin_vision.detectors.field import multi, net

        model = multi.Multi(["east", "west"])
        image = Image.new("RGB", (93, 65), (20, 30, 40))
        with TemporaryDirectory() as folder:
            ck = Path(folder) / "model.pt"
            self.torch.save(
                {
                    "format": multi.FORMAT,
                    "step": 1,
                    "names": model.names,
                    "category_ids": [12, 83],
                    "state": model.state_dict(),
                },
                ck,
            )
            source = load_model("field", device="cpu", checkpoint=ck)
            before = source.predict(image, score=0)
            fast = source.adapter.optimize_cpu()
            self.assertFalse(hasattr(fast, "fit"))
            self.assertFalse(hasattr(fast, "train"))
            self.assertTrue(callable(source.adapter.fit))
            self.assertEqual(fast.categories, source.categories)
            self.assertIsNot(fast.recipe["views"], source.adapter.recipe["views"])
            self.assertNotEqual(
                fast.net.mean.data_ptr(), source.adapter.net.mean.data_ptr()
            )
            result = fast.predict(image, score=0)
            self.assertTrue(result.detections)
            best = result.detections[0]
            self.assertIn(best.category_id, (12, 83))
            filtered = fast.predict(image, score=0, classes=[best.name])
            self.assertEqual(
                filtered.detections,
                [d for d in result.detections if d.name == best.name],
            )
            self.assertFalse(fast.predict(image, score=best.score).detections)
            self.assertEqual(
                result.stats["field_cpu_optimization"], "folded-grouped-v1"
            )
            self.assertEqual(result.stats["weights_sha256"], net.digest(ck))
            self.assertNotIn("field_cpu_optimization", before.stats)
            self.assertEqual(
                before.detections, source.predict(image, score=0).detections
            )

    def test_fixed_trial_order(self):
        from benchmarks.field32_cpu import schedule

        plan = list(schedule())
        self.assertEqual([i for i, repeat, _ in plan if not repeat], list(range(48)))
        self.assertEqual(len(plan), 52)
        self.assertEqual(
            [order for _, _, order in plan[-4:]],
            [order[::-1] for _, _, order in plan[:4]],
        )
        for i, _, order in plan[:48]:
            self.assertEqual(
                set(order),
                {"base", "both", "fold", "compact"} if i < 16 else {"base", "both"},
            )
        self.assertEqual(
            sum(row.index("base") < row.index("both") for _, _, row in plan[:48]), 24
        )
