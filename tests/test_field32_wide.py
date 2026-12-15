"""CPU contracts for the fourth VV Field grid, its geometry and its weights."""

import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from volokitin_vision import load_model


@unittest.skipUnless(
    find_spec("torch") and find_spec("torchvision"), "Install field extra"
)
class WideTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        from volokitin_vision.detectors.field import decode, multi, net, train

        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        cls.addClassCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.set_num_threads(1)
        torch.random.default_generator.manual_seed(42)
        cls.torch, cls.multi, cls.net = torch, multi, net
        cls.decode, cls.train = decode, train
        cls.base = multi.Multi(["stone", "tree"]).eval()
        cls.wide = multi.widen(cls.base)

    @classmethod
    def tearDownClass(cls):
        del cls.base, cls.wide

    def test_widen_copies_without_aliasing_and_preserves_old_outputs(self):
        torch, wide = self.torch, self.wide
        self.assertIsInstance(wide, self.multi.Wide)
        self.assertFalse(wide.training)
        self.assertEqual(wide.steps, (4, 8, 16, 32))
        with self.assertRaises(ValueError):
            self.multi.widen(wide)
        for old, new in ((self.base, wide), (wide.heads[2], wide.heads[3])):
            copied = new.state_dict()
            for name, value in old.state_dict().items():
                self.assertTrue(torch.equal(value, copied[name]), name)
                self.assertNotEqual(value.data_ptr(), copied[name].data_ptr(), name)
        with torch.inference_mode():
            x = torch.randint(256, (1, 3, 128, 160), dtype=torch.uint8)
            outputs = wide(x)
            torch.testing.assert_close(outputs[:3], self.base(x), atol=0, rtol=0)
            self.assertEqual(outputs[3][0].shape, (1, 2, 4, 5))
            self.assertEqual(outputs[3][1].shape, (1, 5, 4, 5))
            p16, p32 = wide.features(x)[-2:]
            torch.testing.assert_close(p32, torch.nn.functional.avg_pool2d(p16, 2))

    def test_640_area_bands_and_inverse_geometry(self):
        torch = self.torch
        encode = self.multi.encoder(self.wide)
        for width, height, expected in (
            (31, 31, [4]),
            (32, 32, [4, 8]),
            (42, 42, [8]),
            (80, 80, [8, 16]),
            (100, 100, [16]),
            (175, 175, [16]),
            (176, 176, [16, 32]),
            (448, 88, [16, 32]),
            (224, 224, [32]),
            (582, 471, [32]),
        ):
            with self.subTest(width=width, height=height):
                box = [13.25, 27.5, 13.25 + width, 27.5 + height]
                src = np.array([[1, *box]], np.float32)
                y = encode(src, (), 640, 2, (0, 0, 640, 640))
                self.assertEqual(y.shape, (8, 34000))
                levels = []
                pos = 0
                for step in (4, 8, 16, 32):
                    n = 640 // step
                    t = torch.from_numpy(y[:, pos : pos + n * n]).reshape(1, 8, n, n)
                    pos += n * n
                    hits = int((t[0, -2] > 0).sum())
                    if not hits:
                        continue
                    levels.append(step)
                    # Decode every assigned cell, including off-center neighbors.
                    pair = (20 * t[:, :2] - 10, t[:, 2:7])
                    result = self.decode.decode(
                        pair, [(640, 640)], 640, 0, step, 6 * step, hits
                    )[0]
                    np.testing.assert_array_equal(result[:, 4].numpy(), 1)
                    np.testing.assert_allclose(
                        result[:, :4].numpy(),
                        np.tile(box, (hits, 1)),
                        atol=1e-4,
                        rtol=0,
                    )
                self.assertEqual(levels, expected)

    def test_large_coco_target_moves_only_to_the_new_grid(self):
        data = np.array([[79, 10, 20, 630, 600]], np.float32)
        for model, count in ((self.base, 33600), (self.wide, 34000)):
            y = self.multi.encoder(model)(data, (), 640, 80, (0, 0, 640, 640))
            self.assertEqual(y.shape, (86, count))
            self.assertTrue(y[79].any())
            self.assertFalse(y[:79].any())
            self.assertFalse(y[79, : count - (640 // model.steps[-1]) ** 2].any())

    def test_custom_labels_and_update_of_new_head(self):
        torch = self.torch
        model = self.train.transfer(self.wide, ("tree", "shell", "stone"))
        self.assertIsInstance(model, self.multi.Wide)
        for old, new in zip(self.wide.heads, model.heads, strict=True):
            torch.testing.assert_close(
                new.detect[-1].weight[[0, 2]], old.detect[-1].weight[[1, 0]]
            )
        model.train().requires_grad_(False)
        head = model.heads[3].requires_grad_(True)
        model.expand32.requires_grad_(True)
        optimizer = torch.optim.SGD(
            (p for p in model.parameters() if p.requires_grad), lr=0.01
        )
        before = [
            p.detach().clone()
            for p in (
                head.detect[-1].bias,
                head.geom[-1].weight,
                model.expand32[1].weight,
            )
        ]
        box = np.array([[1, 5.5, 6.25, 245.5, 246.25]], np.float32)
        y = self.multi.encoder(model)(box, (), 256, 3, (0, 0, 256, 256))
        rgb = np.random.default_rng(42).integers(
            256, size=(256, 256, 3), dtype=np.uint8
        )
        value = self.train.update(model, [(rgb, y)], optimizer)
        self.assertTrue(np.isfinite(value))
        self.assertGreater(head.detect[-1].bias[1].item(), before[0][1].item())
        self.assertFalse(torch.equal(head.geom[-1].weight, before[1]))
        self.assertFalse(torch.equal(model.expand32[1].weight, before[2]))
        # A zero-initialized BN scale gates the dilated kernel on the first step.
        kernel = model.expand32[0].weight
        initial = kernel.detach().clone()
        self.assertTrue(np.isfinite(self.train.update(model, [(rgb, y)], optimizer)))
        self.assertFalse(torch.equal(kernel, initial))

    def test_strict_checkpoint_and_grouped_inference_keep_fourth_grid(self):
        torch, multi = self.torch, self.multi
        record = {
            "format": multi.WIDE_FORMAT,
            "names": self.wide.names,
            "step": 19,
            "state": self.wide.state_dict(),
            "category_ids": [17, 83],
        }
        with self.assertRaises(ValueError):
            self.net.build({**record, "format": multi.FORMAT})
        with self.assertRaises(ValueError):
            self.net.build({**record, "format": "unknown"})
        with self.assertRaises(ValueError):
            self.net.build({**record, "state": self.base.state_dict()})
        # Force the only high-confidence class onto the fourth head. A decoder
        # accidentally limited to three levels would return no detections.
        state = record["state"]
        for i in range(4):
            for k in ("detect", "geom"):
                name = f"heads.{i}.{k}.1.weight"
                state[name] = torch.zeros_like(state[name])
            state[f"heads.{i}.detect.1.bias"] = torch.tensor(
                [-12.0, 12.0 if i == 3 else -12.0]
            )
            state[f"heads.{i}.geom.1.bias"] = torch.tensor([0.0, 0.0, 0.0, 0.0, 10.0])
        with TemporaryDirectory() as folder:
            path = Path(folder) / "wide.pt"
            torch.save(record, path)
            source = load_model("field", device="cpu", checkpoint=path)
            self.assertIsInstance(source.adapter.net, multi.Wide)
            self.assertEqual(source.adapter.step, 19)
            image = Image.new("RGB", (59, 43), (18, 19, 20))
            raw = self.decode.proposals(source.adapter.net, image, core=64, halo=32)
            self.assertEqual(int((raw[:, 5] > 0.95).sum()), 4)
            fast = source.adapter.optimize_cpu()
            result = fast.predict(image, score=0.95)
            self.assertEqual(len(result.detections), 1)
            det = result.detections[0]
            self.assertEqual((det.category_id, det.name), (83, "tree"))
            np.testing.assert_allclose(det.xyxy, (0, 0, 59, 43), atol=1e-5)
