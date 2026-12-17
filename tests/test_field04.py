"""Contract tests for the portable VV Field detector. No downloads or CUDA required."""

import hashlib
import json
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PIL import Image

from volokitin_vision import load_model
from volokitin_vision.detectors import Detection


@unittest.skipUnless(find_spec("torch") and find_spec("torchvision"), "Install field extra")
class Field04Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        from volokitin_vision.detectors.field import v04

        cls.torch, cls.v04 = torch, v04
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.path = cls.root / "source.pt"
        with torch.random.fork_rng(devices=[]):
            net = v04.FieldNet(2)
        cls.record = dict(
            format="vv-field-0.4.0",
            version="0.4.0",
            categories=[(42, "crate"), (3, "person")],
            state=net.state_dict(),
        )
        torch.save(cls.record, cls.path)
        cls.model = load_model("field", device="cpu", checkpoint=cls.path)

    def test_strict_checkpoint_and_local_weights_alias(self):
        t = self.torch
        rng = t.get_rng_state()
        model = load_model("field", weights=self.path, device="cpu")
        self.assertTrue(t.equal(rng, t.get_rng_state()))
        self.assertEqual(
            [(c.head_index, c.category_id) for c in model.categories], [(0, 42), (1, 3)]
        )
        self.assertEqual(
            model.adapter.weights_sha256, hashlib.sha256(self.path.read_bytes()).hexdigest()
        )
        state = self.record["state"]
        for change in (
            dict(version="0.3.0"),
            dict(unknown=True),
            dict(categories=[(1, "person"), (1, "car")]),
            dict(categories=[(1, "person"), (2, "person")]),
            dict(categories=[(False, "x")]),
            dict(categories=["xy"]),
            dict(state=dict(state, std=t.zeros_like(state["std"]))),
            dict(state=dict(state, mean=state["mean"].double())),
            dict(state=dict(state, mean=t.full_like(state["mean"], float("nan")))),
            dict(state={}),
        ):
            with self.assertRaises(ValueError):
                self.v04.FieldDetector({**self.record, **change}, "unused", "cpu")

    def test_whole_defaults_and_class_aware_suppression(self):
        image = Image.new("RGB", (1280, 640))
        # Two same-class boxes at IoU 0.538 must pass the per-view 0.55 NMS intact.
        data = self.torch.tensor(
            [
                [
                    [0, 0, 100, 100, 0, 0.95],
                    [30, 0, 130, 100, 0, 0.9],
                    [0, 0, 100, 100, 1, 0.8],
                    [0, 0, 100, 100, 0, 0.7],
                    [300, 70, 400, 180, 1, 0.25],
                ]
            ]
        )
        with patch.object(self.v04, "decode", return_value=data):
            result = self.model.predict(image)
        self.assertEqual(result.stats["mode"], "whole")
        self.assertEqual(result.stats["iou"], 0.55)
        self.assertEqual(result.stats["input_size"], 640)
        self.assertEqual(result.stats["windows"], [(0, 0, 1280, 640)])
        self.assertEqual([d.category_id for d in result.detections], [42, 42, 3])
        self.assertEqual(result.detections[1].xyxy, (60, 0, 260, 200))
        self.assertEqual(result.version, "0.4.0")

    def test_batch_and_mode_limits(self):
        image = Image.new("RGB", (64, 32))
        for opts in (
            dict(mode="context"),
            dict(mode="native"),
            dict(tile_size=640),
            dict(mode="tiled", tile_size=512),
            dict(mode="tiled", overlap=192),
            dict(input_size=320),
            dict(batch_size=9),
            dict(iou=0.1),
        ):
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                self.model.predict(image, **opts)

    def test_tile_policy_with_custom_merger_or_planner(self):
        image = Image.new("RGB", (727, 650))
        adapter = self.model.adapter
        with patch.object(
            adapter, "predict_batch", side_effect=lambda images, score: [[] for _ in images]
        ):
            a = self.model.predict(image, mode="tiled", merger=lambda rows, iou: list(rows))
            b = self.model.predict(image, mode="tiled", planner=lambda im: [(0, 0, 300, 300)])
            c = self.model.predict(image, mode="tiled", tile_size=448)
        self.assertEqual(a.stats["batch_sizes"], [4, 1])
        self.assertEqual(a.stats["windows"][0], (0, 0, 727, 650))
        self.assertIsNone(b.stats.get("overview_tile_id"))
        self.assertEqual(c.stats["overlap"], 192)
        self.assertEqual(c.stats["detail_size"], 448)

    def test_geometry_and_edge_filter(self):
        views = self.v04.Views(640, 256)
        self.assertEqual(len(views(Image.new("RGB", (7680, 4320)))), 221)

        def detection(x, right):
            return Detection(42, "crate", 0.9, (x, 1, right, 50), 1, (0, 0, 640, 640))

        self.assertTrue(views.eligible(detection(0, 248)))
        self.assertFalse(views.eligible(detection(0, 249)))
        self.assertFalse(views.eligible(detection(600, 637)))
        self.assertTrue(views.eligible(detection(600, 636)))
        self.assertEqual(views(Image.new("RGB", (640, 335))), [(0, 0, 640, 335)])
        canvas, size = self.v04.prepare(Image.new("RGB", (4, 8), "white"))
        self.assertEqual(size, (320, 640))
        self.assertEqual(canvas[0, 319, 0], 255)
        self.assertEqual(canvas[0, 320, 0], 114)

    def test_raw_coco_export_uses_dataset_ids_and_unrounded_width(self):
        adapter = self.model.adapter
        output = [(1.2, 1.7, [[1.1, 2.2, 3.3, 5.5, 1, 0.6]])]
        with patch.object(adapter, "_decoded", return_value=output):
            box = adapter.coco_batch([None], [415])[0][0]
        self.assertEqual((box["image_id"], box["category_id"]), (415, 3))
        self.assertEqual(box["bbox"], [1.2 * 1.1, 1.7 * 2.2, 1.2 * (3.3 - 1.1), 1.7 * (5.5 - 2.2)])

    @unittest.skipUnless(find_spec("pycocotools"), "Install coco extra")
    def test_coco_report_uses_original_references_and_stages_failures(self):
        from volokitin_vision.detectors.field.v04 import coco

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "report"
            (root / "annotations").mkdir()
            (root / "val2017").mkdir()
            labels = root / "annotations/instances_val2017.json"
            labels.write_text(
                json.dumps(
                    {
                        "categories": [{"id": 3, "name": "person"}, {"id": 42, "name": "crate"}],
                        "images": [{"id": 13, "width": 100, "height": 50, "file_name": "a.jpg"}],
                        "annotations": [
                            {
                                "id": i,
                                "category_id": cid,
                                "image_id": 13,
                                "bbox": [0, 0, 10, 10],
                                "area": 100,
                                "iscrowd": 0,
                            }
                            for i, cid in enumerate([3, 42], 1)
                        ],
                    }
                )
            )
            adapter = self.model.adapter
            with self.assertRaisesRegex(ValueError, "original"):
                coco.evaluate(adapter, root, out)
            pin = hashlib.sha256(labels.read_bytes()).hexdigest()
            with patch.object(coco, "LABELS", pin):
                with self.assertRaisesRegex(ValueError, "COCO-80"):
                    coco.evaluate(adapter, root, out)
                with patch.object(adapter, "categories", self.model.categories[::-1]):
                    with self.assertRaises(FileNotFoundError):
                        coco.evaluate(adapter, root, out)
                    self.assertFalse(out.exists())
                    Image.new("RGB", (100, 50)).save(root / "val2017/a.jpg")
                    with patch.object(
                        adapter,
                        "_decoded",
                        return_value=[(1.0, 1.0, [[0, 0, 10, 10, i, 0.8] for i in [0, 1]])],
                    ):
                        metrics = coco.evaluate(adapter, root, out)
                    self.assertAlmostEqual(metrics["AP"], 100)
                    report = json.loads((out / "report.json").read_text())
                    self.assertEqual(
                        report["predictions_sha256"],
                        hashlib.sha256((out / "predictions.jsonl").read_bytes()).hexdigest(),
                    )
                    with self.assertRaises(FileExistsError):
                        coco.evaluate(adapter, root, out)
