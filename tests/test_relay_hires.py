"""Relay adapters use contiguous output heads and preserve COCO ID gaps."""

import unittest
from importlib.util import find_spec
from types import SimpleNamespace


@unittest.skipUnless(
    find_spec("torch") and find_spec("torchvision"), "Install Field dependencies"
)
class TestRelayAdapter(unittest.TestCase):
    def setUp(self):
        import torch

        from benchmarks.relay_hires import IDS, RelayAdapter

        def infer(images):
            n = len(images)
            scores = torch.full((n, 300, 80), -20.0)
            scores[:, 0, 79] = 5
            boxes = torch.full((n, 300, 4), 0.5)
            return scores, boxes

        self.adapter = RelayAdapter
        self.fake = SimpleNamespace(
            IDS=IDS,
            HASHES={"R3": "x"},
            open_detector=lambda variant, device: infer,
            norm=lambda pixels, device: pixels,
        )

    def test_batch_pixels_and_class(self):
        from PIL import Image

        from volokitin_vision import Model

        model = Model(self.adapter(implementation=self.fake))
        photo = Image.new("RGB", (200, 120))
        result = model.predict(photo, mode="whole")
        self.assertEqual(len(result.detections), 1)
        item = result.detections[0]
        self.assertEqual((item.category_id, item.name), (90, "toothbrush"))
        self.assertEqual(item.xyxy, (50, 30, 150, 90))
        self.assertEqual(result.stats["weights_sha256"], "x")
        self.assertFalse(
            model.predict(photo, mode="context", classes=["person"]).detections
        )

    def test_invalid_inputs(self):
        adapter = self.adapter(implementation=self.fake)
        self.assertEqual(adapter.predict_batch([], 0), [])
        with self.assertRaises(ValueError):
            adapter.predict_batch([], 0, input_size=512)
        self.fake.IDS = list(reversed(self.fake.IDS))
        with self.assertRaises(ValueError):
            self.adapter(implementation=self.fake)
