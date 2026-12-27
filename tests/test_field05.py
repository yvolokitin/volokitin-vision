"""Public E60 preview contract, using local synthetic weights only."""

import hashlib
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PIL import Image

from volokitin_vision import load_model


@unittest.skipUnless(find_spec("torch") and find_spec("torchvision"), "Install field extra")
class Field05Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from volokitin_vision.detectors.field import v05
        from volokitin_vision.detectors.rfdetr.classes import COCO

        cls.torch, cls.v05 = torch, v05
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.path = Path(tmp.name) / "fixture.pt"
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(5)
            cls.record = dict(
                format=v05.FORMAT, tag="E60", resolution=640, bn_sha256=v05.BN_SHA256,
                parameters=9_959_669, categories={c.category_id: c.name for c in COCO},
                state=v05.FieldNet(80).state_dict(), strip=v05.Strip(275).state_dict(),
                match=v05.Match(77).state_dict(),
            )
        torch.save(cls.record, cls.path)
        cls.pin = hashlib.sha256(cls.path.read_bytes()).hexdigest()
        with patch.object(v05, "WEIGHTS_SHA256", cls.pin):
            cls.model = load_model("field", device="cpu", checkpoint=cls.path)

    def test_exact_snapshot_and_head_order(self):
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            load_model("field", weights=self.path, device="cpu")
        with patch.object(self.v05, "WEIGHTS_SHA256", self.pin):
            rng = self.torch.get_rng_state()
            model = load_model("field", weights=self.path, device="cpu")
            self.assertTrue(self.torch.equal(rng, self.torch.get_rng_state()))
            self.assertEqual(model.adapter.weights_sha256, self.pin)
            self.assertEqual(len(model.categories), 80)
            self.assertEqual(model.categories[-1].head_index, 79)
            self.assertEqual(model.categories[-1].category_id, 90)
            for change in (
                dict(tag="E100"), dict(bn_sha256="changed"), dict(resolution=320),
                dict(categories=dict(reversed(self.record["categories"].items()))),
            ):
                with self.subTest(field=next(iter(change))), self.assertRaises(ValueError):
                    self.v05.FieldDetector({**self.record, **change}, self.pin, "cpu")

    def test_geometry_and_padding(self):
        for size, expected in [((1280, 640), (640, 453)), ((100, 800), (120, 640))]:
            with self.subTest(size=size):
                pixels, resized = self.v05.prepare(Image.new("RGB", size, "white"))
                self.assertEqual(resized, expected)
                self.assertEqual(pixels.shape, (640, 640, 3))
                self.assertTrue((pixels[expected[1] - 1, expected[0] - 1] == 255).all())
                self.assertTrue((pixels[-1, -1] == 114).all())

    def test_uniform_guard_preserves_one_channel_change_and_order(self):
        flat = Image.new("RGB", (1920, 1080), (92, 108, 137))
        near = flat.copy()
        near.putpixel((1919, 1079), (92, 108, 138))
        adapter = self.model.adapter
        with patch.object(adapter, "_decoded", return_value=[]) as forward:
            self.assertEqual(self.model.predict(flat).detections, [])
            forward.assert_not_called()
            self.assertEqual(adapter.coco_batch([flat, near, flat], [91, 23, 8]), [[], [], []])
            forward.assert_called_once_with([near], [23])
        with self.assertRaises(ValueError):
            adapter.coco_batch([near, flat], [7, 7])
        with self.assertRaises(ValueError):
            adapter.coco_batch([], [])

    def test_api_scores_and_already_suppressed_boxes(self):
        image = Image.new("RGB", (100, 100))
        image.putpixel((30, 30), (10, 10, 10))
        rows = [
            dict(image_id=0, category_id=90, bbox=[1, 2, 20, 32], score=score)
            for score in [0.25, 0.8, 0.9]
        ]
        with patch.object(self.model.adapter, "_decoded", return_value=rows):
            result = self.model.predict(image, classes=["toothbrush"])
        self.assertEqual([d.score for d in result.detections], [0.9, 0.8])
        self.assertEqual(result.detections[0].xyxy, (1, 2, 21, 34))
        self.assertEqual(result.stats["parameters"], 9_959_669)
        self.assertEqual(result.stats["pre_nms_topk"], 800)
        self.assertEqual(result.stats["input_size"], 640)
        self.assertEqual(result.stats["mode"], "whole")
        self.assertEqual(result.version, self.v05.VERSION)

    def test_inference_only(self):
        im = Image.new("RGB", (30, 20))
        for opts in [dict(mode="tiled"), dict(input_size=512), dict(iou=0.1), dict(batch_size=9)]:
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                self.model.predict(im, **opts)
        with self.assertRaisesRegex(ValueError, "does not support training"):
            self.model.train(self.path.parent / "missing", 1, self.path.parent / "new")

    def test_dense_path(self):
        image = Image.new("RGB", (65, 96))
        image.paste("white", (1, 20, 25, 32))
        rows, = self.model.adapter.coco_batch([image], [37])
        self.assertTrue(0 < len(rows) <= 100)
        self.assertEqual(rows, sorted(rows, key=lambda row: -row["score"]))
        for row in rows:
            self.assertEqual(row["image_id"], 37)
            self.assertIn(row["category_id"], self.record["categories"])
            x, y, w, h = row["bbox"]
            self.assertTrue(0 <= x < x + w <= image.width + 1e-6)
            self.assertTrue(0 <= y < y + h <= image.height + 1e-6)
