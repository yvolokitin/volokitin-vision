"""Model-free execution, validation and export tests."""
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from PIL import Image

from volokitin_vision.detectors import Category, Prediction
from volokitin_vision.detectors.rfdetr import COCO
from volokitin_vision.inference import predict


class Stub:
    categories = (Category(7, "rider", 0), Category(42, "bike", 1))
    device, backend, version = "cpu", "test", "1"

    def synchronize(self):
        pass


class Crops(Stub):
    def predict_batch(self, images, score):
        return [[Prediction(i, 0.9, (1, 2, 9, 8)) for i in (0, 1, 2)] for image in images]


class Native(Stub):
    def __init__(self):
        self.seen = []

    def predict_frame(self, image, score):
        self.seen.append((image.size, image.getpixel((image.width - 1, image.height - 1))))
        return [Prediction(0, 0.8, (7670, 4300, 7680, 4320))]


class InferenceTests(unittest.TestCase):
    def test_native_8k_receives_one_unscaled_frame(self):
        image = Image.new("RGB", (7680, 4320))
        image.putpixel((7679, 4319), (10, 11, 12))
        native = Native()
        result = predict(native, image, merger=lambda *args: self.fail("double merge"))
        self.assertEqual(native.seen, [((7680, 4320), (10, 11, 12))])
        self.assertEqual(result.detections[0].xyxy, (7670, 4300, 7680, 4320))
        self.assertEqual(result.stats["mode"], "native")
        with self.assertRaises(ValueError):
            predict(native, image, mode="tiled")

    def test_sparse_classes_tail_and_no_car_dependency(self):
        image = Image.new("RGB", (35, 10))
        opts = dict(tile_size=16, overlap=4, batch_size=2)
        result = predict(Crops(), image, **opts)
        self.assertEqual(result.stats["batch_sizes"], [2, 1])
        self.assertEqual([d.category_id for d in result.detections], [7, 7, 7, 42, 42, 42])
        self.assertEqual(result.detections[-1].xyxy, (20, 2, 28, 8))
        result = predict(Crops(), image, classes=iter(["bike"]), **opts)
        self.assertEqual({d.name for d in result.detections}, {"bike"})
        for names in (["car"], [], "bike"):
            with self.assertRaises(ValueError):
                predict(Crops(), image, classes=names)
        self.assertEqual(predict(Crops(), image, mode="whole", score=0.9).detections, [])
        with self.assertRaises(ValueError):
            predict(Crops(), image, planner=lambda _: [(0.3, 0, 10, 10)])

    def test_oom_reduces_batch_without_changing_boxes(self):
        class Small(Crops):
            def predict_batch(self, images, score):
                if len(images) > 1:
                    raise RuntimeError("MPS backend out of memory")
                return super().predict_batch(images, score)

        image = Image.new("RGB", (35, 10))
        opts = dict(tile_size=16, overlap=4, batch_size=3)
        with self.assertWarns(RuntimeWarning):
            result = predict(Small(), image, **opts)
        self.assertEqual(result.stats["batch_sizes"], [1, 1, 1])
        self.assertEqual(result.stats["calls"], 4)
        self.assertEqual(result.detections, predict(Crops(), image, **opts).detections)

    def test_exif_and_coco_export(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            image = Image.new("RGB", (40, 20))
            exif = image.getexif()
            exif[274] = 6
            path = root / "rotated.jpg"
            image.save(path, exif=exif)
            result = predict(Crops(), path)
            self.assertEqual((result.width, result.height), (20, 40))
            result.save_overlay(root / "overlay.jpg")
            with Image.open(root / "overlay.jpg") as overlay:
                self.assertEqual(overlay.size, (20, 40))
            result.save_json(root / "result.json")
            result.save_coco(root / "coco.json", 900)
            row = json.loads((root / "coco.json").read_text())[0]
            self.assertEqual(row, {"category_id": 7, "bbox": [1, 2, 8, 6], "image_id": 900, "score": 0.9})
            with self.assertRaises(ValueError):
                result.save_json(path)

    def test_offline_coco_and_light_imports(self):
        self.assertEqual(len(COCO), 80)
        self.assertEqual(COCO[0], Category(1, "person", 1))
        self.assertEqual(COCO[-1], Category(90, "toothbrush", 90))
        code = ("import sys, volokitin_vision.cli as cli\n"
                "cli.main()\n"
                "assert not {'torch', 'rfdetr', 'vv', 'volokitin_vision.models.carmap'} & sys.modules.keys()")
        proc = subprocess.run([sys.executable, "-c", code, "classes"], capture_output=True, check=True)
        self.assertEqual(json.loads(proc.stdout), [asdict(c) for c in COCO])

    def test_cli_guards_inputs(self):
        for args in (["predict", "a", "--weights", "w", "--json", "w"],
                     ["predict", "a", "--overlay", "a"],
                     ["evaluate", "--dataset", ".", "--json", "valid/_annotations.coco.json"]):
            result = subprocess.run([sys.executable, "-m", "volokitin_vision.cli", *args], capture_output=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn(b"output paths" if args[0] == "predict" else b"outside", result.stderr)
