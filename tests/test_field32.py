"""Contract tests for the standalone VV Field checkpoints and native geometry."""

import json
import random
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
class FieldTests(unittest.TestCase):
    def test_released_coco_recipes_reuse_the_live_decoder(self):
        from unittest.mock import patch

        from tools.pack_cocolab import RECIPES

        image = Image.new("RGB", (37, 29))
        raw = np.array([[0, 0, 35, 29, 0, 0.88, 0.91]], np.float32)
        for mode, count in (("fast", 1), ("quality", 6)):
            with self.subTest(mode=mode):
                recipe = self.decode.checked(RECIPES[mode])
                cached = self.decode.combine([raw] * count, image.size, recipe)
                with patch.object(self.decode, "proposals", return_value=raw) as draw:
                    live = self.decode.infer(None, image, recipe)
                self.assertEqual(draw.call_count, count)
                np.testing.assert_array_equal(live, cached)
                with self.assertRaises(ValueError):
                    self.decode.combine([], image.size, recipe)

    @classmethod
    def setUpClass(cls):
        import torch

        from volokitin_vision.detectors.field import decode, multi, net

        cls.torch, cls.decode, cls.net, cls.multi = torch, decode, net, multi
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        cls.torch.set_num_threads(cls.threads)

    def test_core_coverage_and_context(self):
        image = np.random.default_rng(42).integers(
            256, size=(191, 353, 3), dtype=np.uint8
        )
        seen = np.zeros(image.shape[:2], dtype=int)
        for (x, y, w, h), tile in self.decode.blocks(Image.fromarray(image), 96, 32):
            seen[y : y + h, x : x + w] += 1
            np.testing.assert_array_equal(
                tile[32 : 32 + h, 32 : 32 + w], image[y : y + h, x : x + w]
            )
            if x:
                np.testing.assert_array_equal(tile[32, :32], image[y, x - 32 : x])
        self.assertTrue((seen == 1).all())

    def test_grid_decoding_masks_padding(self):
        for step in (4, 8, 16):
            size = 128 // step
            logits = self.torch.full((1, 2, size, size), -12.0)
            geom = self.torch.zeros((1, 5, size, size))
            start = 32 // step
            logits[0, 1, start, start] = 5
            logits[0, 0, start, start + 1] = 20
            geom[0, 0, start, start] = 0.5
            values = self.decode.decode(
                (logits, geom), [(1, 1)], 64, 32, step, 6 * step, 8
            )
            row = values[0, 0].numpy()
            np.testing.assert_allclose(
                row[:5], [-2 * step, -2.5 * step, 4 * step, 3.5 * step, 1]
            )
            self.assertEqual(int((values[0, :, 7] > 0).sum()), 2)

    def test_head_collision_and_ignore(self):
        data = np.array([[0, 19, 17, 29, 39], [1, 62, 47, 122, 107]], np.float32)
        target = self.multi.targets(data, [(0, 0, 60, 55)], 128, 2, (4, 4, 125, 124))
        self.assertEqual(target[-1, 0], 0)
        self.assertEqual(target[-1, 32 * 5 + 5], 0)
        self.assertTrue((target[:2].sum(axis=0) <= 1).all())
        self.assertTrue((target[:2].sum(axis=1) > 0).all())
        self.assertTrue((target[-1][target[-2] > 0] == 1).all())

    def test_labels_and_loss_gradients(self):
        for arch, encoder in [
            (self.net.Field, self.net.labels),
            (self.multi.Multi, self.multi.targets),
        ]:
            data = np.array([[0, 20, 20, 31, 42], [1, 2, 2, 124, 120]], np.float32)
            target = encoder(data, (), 128, 2, (0, 0, 128, 128))
            self.assertTrue((target[:2].reshape(2, -1).sum(axis=1) > 0).all())
            model = arch(("a", "b"))
            pred = model(self.torch.zeros(1, 3, 128, 128))
            y = self.torch.from_numpy(target)[None]
            loss = (
                self.net.objective(pred, y)
                if arch == self.net.Field
                else self.multi.loss(pred, y, 1.0)
            )
            loss.backward()
            self.assertTrue(self.torch.isfinite(loss))
            self.assertTrue(
                all(
                    p.grad is not None and self.torch.isfinite(p.grad).all()
                    for p in model.parameters()
                )
            )

    def test_voting_cannot_mix_classes(self):
        inp = np.array(
            [
                [0, 0, 10, 10, 0, 0.9, 0.8],
                [1, 1, 11, 11, 1, 0.8, 0.8],
                [2, 2, 12, 12, 0, 0.7, 0.8],
            ],
            np.float32,
        )
        out = self.decode.finish(inp, iou=0.4, vote=0.4, power=1.0)
        self.assertEqual(len(out), 2)
        self.assertAlmostEqual(float(out[0, 0]), 0.875, places=5)
        self.assertEqual(out[1, 0], 1.0)
        self.assertEqual(len(self.decode.finish(inp, iou=0.4, person=True)), 1)

    def test_very_large_and_tiny_target(self):
        from volokitin_vision.detectors.field.sample import sample

        image = Image.new("RGB", (1260, 920))
        for box in [(0, 0, 1260, 920), (102, 2, 104, 4), (0, 0, 1200, 4)]:
            f = SimpleNamespace(boxes=[(1, box)], ignored=[])
            for seed in range(6):
                _, target = sample(
                    f,
                    128,
                    random.Random(seed),
                    focus=box,
                    image=image,
                    classes=1,
                    encoder=self.multi.targets,
                )
                self.assertGreater(target[0].sum(), 0)

    def test_checkpoint_roundtrip(self):
        from volokitin_vision.detectors.field import VIS_NAMES, metadata

        with TemporaryDirectory() as d:
            path = Path(d) / "vv.pt"
            model = self.net.Field(("orange", "apple"))
            ck = {
                "format": self.net.FORMAT,
                "step": 6,
                "names": model.names,
                "state": model.state_dict(),
                "category_ids": [19, 4],
            }
            self.torch.save(ck, path)
            restored = load_model("field", checkpoint=path, device="cpu")
            self.assertEqual([c.category_id for c in restored.categories], [19, 4])
            with self.assertRaises(ValueError):
                metadata(dict(ck, person=True))
            self.assertEqual(
                metadata({"names": VIS_NAMES, "person": True})[0].name, "person"
            )
            for invalid in [
                dict(ck, category_ids=[3, 3]),
                dict(ck, format="other"),
                dict(ck, recipe={"views": [[10, 1]]}),
                dict(ck, step=True),
                dict(ck, state=dict(ck["state"], std=self.torch.zeros_like(model.std))),
            ]:
                self.torch.save(invalid, path)
                with self.assertRaises(ValueError):
                    load_model("field", device="cpu", checkpoint=path)
            with self.assertRaises(ValueError):
                load_model("field", device="cpu")

    def test_bfloat16_does_not_round_away_partial_row_or_column(self):
        t = self.torch
        scores = t.full((2, 1, 160, 160), -12.0, dtype=t.bfloat16)
        geo = t.zeros(2, 5, 160, 160, dtype=t.bfloat16)
        scores[0, 0, 10, 64] = scores[1, 0, 64, 10] = 8
        scores[0, 0, 10, 65] = scores[1, 0, 65, 10] = 12  # padding
        rows = self.decode.decode(
            (scores, geo), [(257, 640), (640, 257)], 640, 0, 4, 24, 1
        )
        self.assertTrue((rows[:, 0, 5] > 0.99).all())
        centers = (rows[:, 0, :2] + rows[:, 0, 2:4]) / 2
        t.testing.assert_close(centers, t.tensor([[258.0, 42.0], [42.0, 258.0]]))

    def test_renamed_class_cannot_reuse_an_exact_class_match(self):
        from volokitin_vision.datasets.coco import Frame, pixel_digest
        from volokitin_vision.detectors.field.train import associate

        t = self.torch
        with TemporaryDirectory() as d:
            path = Path(d) / "train.png"
            rgb = Image.new("RGB", (128, 128))
            rgb.save(path)
            example = Frame(path, 1, 128, 128, ((7, (8, 8, 48, 48)),), (1,), (), pixel_digest(rgb))
            source = t.nn.Conv2d(3, 1, 1)
            source.names = ["person"]
            source.forward = lambda x: (
                t.full((len(x), 1, 4, 4), 6.0), t.full((len(x), 5, 4, 4), 6.0)
            )
            matched, _ = associate(source, SimpleNamespace(train=[example]),
                                   ["person", "cart"], {1: 1, 7: 2}, 42)
            self.assertEqual(matched, {0: 0})

    def test_fit_transfers_and_preserves_input(self):
        with TemporaryDirectory() as d:
            folder = Path(d)
            net = self.net.Field(("east", "west"))
            path = folder / "first.pt"
            self.torch.save(
                {
                    "format": self.net.FORMAT,
                    "names": net.names,
                    "step": 20,
                    "state": net.state_dict(),
                },
                path,
            )
            before = load_model("field", checkpoint=path, device="cpu")
            for i, split in enumerate(("train", "valid"), 1):
                dest = folder / split
                dest.mkdir()
                Image.new("RGB", (100, 68), (i, 85, 110)).save(dest / "image.png")
                item = {
                    "categories": [
                        {"id": 7, "name": "west"},
                        {"id": 44, "name": "blue"},
                    ],
                    "images": [
                        {
                            "id": i,
                            "file_name": "image.png",
                            "width": 100,
                            "height": 68,
                            "group_id": str(i),
                        }
                    ],
                    "annotations": [
                        {
                            "id": i,
                            "image_id": i,
                            "category_id": 7,
                            "bbox": [10, 18, 53, 24],
                        },
                        {
                            "id": i + 10,
                            "image_id": i,
                            "category_id": 44,
                            "bbox": [77, 22, 12, 7],
                        },
                    ],
                }
                (dest / "_annotations.coco.json").write_text(json.dumps(item))
            run = before.train(
                folder, 1, folder / "run", input_size=128, require_groups=True
            )
            after = load_model("field", checkpoint=run.checkpoint, device="cpu")
            self.assertEqual([c.category_id for c in after.categories], [7, 44])
            self.assertEqual(before.adapter.step, 20)
            self.assertEqual(after.adapter.step, 22)
            self.assertTrue(
                all(
                    self.torch.equal(v, before.adapter.net.state_dict()[k])
                    for k, v in net.state_dict().items()
                )
            )
            rgb = Image.new("RGB", (147, 98))
            self.assertEqual(
                after.predict(rgb, score=0).detections,
                run.model.predict(rgb, score=0).detections,
            )
