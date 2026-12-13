"""Inject a CPU-only detector to exercise collection and replay."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from benchmarks.collect import collect, replay, verify
from volokitin_vision.datasets import load_dataset
from volokitin_vision.detectors import Category, Prediction
from volokitin_vision.inference import predict


class Stub:
    categories = (Category(42, "kite", 8),)
    device, dtype, backend, version = "cpu", "float32", "stub", "1"
    runtime = "CPU stub"
    weights_sha256 = "a" * 64
    max_detections = 2

    def __init__(self):
        self.adapter = self
        self.requests = 0

    def synchronize(self):
        pass

    def predict(self, path, **kwargs):
        self.requests += 1
        return predict(self, path, **kwargs)

    def predict_batch(self, images, score, *, input_size):
        return [[Prediction(8, 0.11, (0, 0, 5, 6)), Prediction(8, 0.10, (0, 0, 5, 6))]
                for image in images]


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        for split, ids in (("train", [99]), ("valid", [23, 58])):
            folder = root / split
            folder.mkdir()
            for i in ids:
                Image.new("RGB", (10, 7), (i, 1, 2)).save(folder / f"{i}.png")
            data = {
                "categories": [{"id": 42, "name": "kite"}],
                "images": [{"id": i, "file_name": f"{i}.png", "width": 10, "height": 7} for i in ids],
                "annotations": [{"id": 1, "image_id": ids[0], "category_id": 42, "bbox": [0, 0, 5, 6]}],
            }
            (folder / "_annotations.coco.json").write_text(json.dumps(data))
        self.output = root / "benchmark"
        self.cfg = json.loads((Path(__file__).resolve().parents[1] / "configs/hires.json").read_text())
        self.ds = load_dataset(root)

    def test_collection_warmups_replay_and_missing_id(self):
        model = Stub()
        result = collect(self.ds, self.cfg, self.output, lambda: model)
        self.assertEqual(model.requests, 3 * (1 + 3 * 2))
        self.assertEqual(result["whole-960"]["samples"], 6)
        self.assertEqual(verify(self.output), result)
        manifest = json.loads((self.output / "manifest.json").read_text())
        self.assertEqual(manifest["runtime"], "CPU stub")
        self.assertIn("machine", manifest["hardware"])
        records = self.output / "frames.jsonl"
        lines = records.read_text().splitlines(keepends=True)
        first = json.loads(lines[0])
        self.assertEqual(first["weights_sha256"], Stub.weights_sha256)
        self.assertEqual(len(first["candidates"]), 2)
        self.assertEqual(len(first["detections"]), 1)
        self.assertEqual(first["stats"]["batch_sizes"], [1])
        self.assertEqual(first["stats"]["windows"], [[0, 0, 10, 7]])
        self.assertEqual(replay(self.output, 0.10)["whole-512"]["classes"]["kite"]["tp"], 1)
        self.assertEqual(replay(self.output, 0.25)["whole-512"]["classes"]["kite"]["fn"], 1)
        with self.assertRaisesRegex(ValueError, "recorded floor"):
            replay(self.output, 0)
        records.write_text("".join(lines[1:]))
        with self.assertRaisesRegex(ValueError, "Missing"):
            verify(self.output)
        records.write_text("".join([lines[1], *lines[1:]]))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            verify(self.output)

    def test_invalid_floor_iou_batches_and_retry_accounting(self):
        expected = collect(self.ds, self.cfg, self.output, Stub)
        records = self.output / "frames.jsonl"
        lines = records.read_text().splitlines(keepends=True)
        first = json.loads(lines[0])

        def update(**changes):
            row = {**first, "stats": {**first["stats"], **changes}}
            records.write_text(json.dumps(row) + "\n" + "".join(lines[1:]))

        for changes in ({"score": 0.1}, {"iou": 0.4}, {"batch_sizes": [0, 1]},
                        {"batch_sizes": [2, -1]}, {"batch_sizes": [True]}, {"batch_sizes": [2]},
                        {"calls": 0}, {"calls": 1, "retries": [{"stage": "detector"}]}):
            update(**changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                verify(self.output)
        update(retries=[{"stage": "crop"}, {"stage": "detector"}, {}], calls=3)
        self.assertEqual(verify(self.output), expected)
        manifest = self.output / "manifest.json"
        meta = json.loads(manifest.read_text())
        manifest.write_text(json.dumps({**meta, "score_exclusive": 0.0}))
        with self.assertRaisesRegex(ValueError, "Manifest score floor"):
            replay(self.output, 0.0)

    def test_rejects_mismatched_classes_and_high_floor(self):
        fake = Stub()
        fake.categories = (Category(5, "kite", 8),)
        with self.assertRaisesRegex(ValueError, "category IDs"):
            collect(self.ds, self.cfg, self.output, lambda: fake)
        with self.assertRaisesRegex(ValueError, "floor"):
            collect(self.ds, {**self.cfg, "score": 0.25}, self.output, Stub)
        self.assertFalse(self.output.exists())
