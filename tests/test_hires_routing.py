"""Offline route decisions, object transitions, spatial FP pairing and provenance."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from benchmarks.collect import collect
from benchmarks.routing import diagnose
from volokitin_vision.datasets import load_dataset
from volokitin_vision.detectors import Category, Prediction
from volokitin_vision.inference import predict


class Scene:
    categories = (Category(7, "person", 0),)
    device, dtype, backend, version = "cpu", "float32", "fixture", "1"
    weights_sha256 = "4" * 64
    max_detections = 4

    def __init__(self):
        self.adapter = self

    def synchronize(self):
        pass

    def predict(self, path, **kwargs):
        return predict(self, path, **kwargs)

    def predict_batch(self, images, score, *, input_size):
        def person(left, score=0.8):
            return Prediction(0, score, (left, 10, left + 20, 40))

        if len(images) == 1:
            return [[person(120), person(200), person(300), person(1200, 0.25)]]
        return [
            [person(201), person(500)], [person(1200 - 832)],
            [person(1880 - 1664)], [],
        ]


class RoutingTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.records = self.root / "records"
        for split in ("train", "valid"):
            directory = self.root / split
            directory.mkdir()
            image = Image.new("RGB", (3520, 64), "white" if split == "train" else "black")
            # Tile 3 has strong local structure and no coarse prediction.
            for x in range(2800, 3500, 2):
                image.paste("white", (x, 0, x + 1, 64))
            image.save(directory / "frame.png")
            data = {
                "categories": [{"id": 7, "name": "person"}],
                "images": [{"id": 88, "file_name": "frame.png", "width": 3520, "height": 64}],
                "annotations": [{"id": aid, "image_id": 88, "category_id": 7, "bbox": [x, 10, 20, 30]}
                                for aid, x in [(10, 120), (20, 1200), (30, 1880)]],
            }
            (directory / "_annotations.coco.json").write_text(json.dumps(data))
        config = json.loads((Path(__file__).resolve().parents[1] / "configs/hires.json").read_text())
        collect(load_dataset(self.root), config, self.records, Scene)

    def test_decisions_and_spatial_transitions(self):
        frame = diagnose(self.records, self.root)["frames"][0]
        self.assertEqual(frame["coarse"]["hit_ids"], [10])
        self.assertEqual(frame["full"]["hit_ids"], [20, 30])
        plans = {(r["strategy"], r["budget_pct"]): r for r in frame["routes"]}
        self.assertEqual(len(plans), 16)
        self.assertEqual(plans["coarse", 50]["selected"], [0, 1])
        self.assertEqual(plans["local", 50]["selected"], [0, 3])
        self.assertEqual(plans["gt_greedy", 50]["selected"], [1, 2])
        uniform = plans["uniform", 10]
        self.assertEqual(uniform["selected"], [2])
        self.assertEqual(uniform["gained_ids"], [30])
        self.assertEqual(uniform["outside"]["gt_ids"], [10, 20])
        self.assertEqual(uniform["outside"]["missed_full_hits"], [20])
        self.assertEqual(uniform["outside"]["tp"], 1)
        for (_, pct), row in plans.items():
            if pct == 100:
                self.assertEqual(row["gained_ids"], [20, 30])
                self.assertEqual(row["lost_ids"], [10])
                self.assertEqual(row["new_fp_xyxy"], [[500, 10, 520, 40]])
                self.assertEqual(row["lost_fp_xyxy"], [[300, 10, 320, 40]])
                self.assertEqual((row["new_fp"], row["lost_fp"], row["delta_fp"]), (1, 1, 0))
                self.assertEqual(row["outside"]["gt_ids"], [])

    def test_require_recorded_annotations_and_pixel_digest(self):
        source = self.root / "valid/_annotations.coco.json"
        data = json.loads(source.read_text())
        source.write_text(json.dumps({**data, "annotations": []}))
        with self.assertRaisesRegex(ValueError, "Annotation mismatch"):
            diagnose(self.records, self.root)
        source.write_text(json.dumps(data))
        Image.new("RGB", (3520, 64), "blue").save(self.root / "valid/frame.png")
        with self.assertRaisesRegex(ValueError, "RGB digest"):
            diagnose(self.records, self.root)
