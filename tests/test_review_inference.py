"""Regression cases for seam reconstruction, corrupted pixels and publication."""
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from volokitin_vision import load_model, register_adapter
from volokitin_vision.detectors import Category, Detection, Prediction
from volokitin_vision.evaluation import metrics, average_precision
from volokitin_vision.export.files import stage_outputs
from volokitin_vision.images import open_rgb
from volokitin_vision.inference import predict
from volokitin_vision.tiling import grid, nms, project
from volokitin_vision.tiling.seams import seam_nms


class Crops:
    categories = (Category(1, "person", 0), Category(2, "bike", 1))
    device, backend, version = "cpu", "test", "1"
    settings = dict(tile_size=64, overlap=16, input_size=96)

    def synchronize(self):
        pass

    def predict_batch(self, images, score, *, input_size):
        self.input_size = input_size
        return [[Prediction(0, .8, (1, 1, 12, 12)), Prediction(7, 1, (0, 0, 4, 4)),
                 Prediction(1, -1, (0, 0, 4, 4)), Prediction(1, .9, (0, 0, 0, 4))] for _ in images]


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.source = self.root / "source.jpg"
        Image.new("RGB", (128, 128)).save(self.source)

    def test_fragment_corner_and_larger_than_tile(self):
        for box in ((30, 20, 60, 30), (36, 20, 60, 30), (30, 30, 60, 60), (10, 10, 190, 140)):
            candidates = []
            for idx, w in enumerate(grid(200, 150, 64, 16)):
                pred = Prediction(0, .95 if idx else .7, tuple(v-w[j % 2] for j, v in enumerate(box)))
                det = project(pred, w, idx, Crops.categories[0])
                if det:
                    candidates.append(det)
            merged = seam_nms(candidates, 0.5)
            self.assertEqual([d.xyxy for d in merged], [box])
            self.assertEqual(merged, seam_nms(reversed(candidates), 0.5))
            self.assertGreater(len(nms(candidates, 0.5)), 1)

    def test_preserve_adjacent_objects_nested_box_and_other_class(self):
        left, right = grid(112, 64, 64, 16)
        boxes = [
            Detection(1, "person", .7, (30, 0, 60, 60), 0, left),
            Detection(1, "person", .9, (48, 0, 60, 60), 1, right),
            Detection(1, "person", .85, (48, 5, 76, 24), 1, right),
            Detection(1, "person", .75, (50, 20, 55, 30), 1, right),
            Detection(2, "bike", .8, (48, 0, 60, 60), 1, right),
        ]
        self.assertEqual(set(seam_nms(boxes, .5)), set(boxes) - {boxes[1]})

    def test_memory_variants_and_saved_geometry(self):
        for message in ("MPS: Invalid buffer size", "can't allocate memory", "cannot allocate memory"):
            class Limited(Crops):
                def predict_batch(self, images, score, **kwargs):
                    if len(images) > 1:
                        raise RuntimeError(message)
                    return super().predict_batch(images, score, **kwargs)
            model = Limited()
            with self.assertWarns(RuntimeWarning):
                result = predict(model, self.source)
            self.assertEqual(result.stats["windows"], grid(128, 128, 64, 16))
            self.assertEqual(model.input_size, 96)
            for key in ("invalid_score", "invalid_box", "unknown_head"):
                self.assertEqual(result.stats["dropped"][key], 9)
            with self.assertWarnsRegex(UserWarning, "Overriding checkpoint"):
                predict(model, self.source, mode="whole", input_size=128)
            self.assertEqual(model.input_size, 128)

    def test_high_depth_and_bomb_refusal(self):
        for mode in ("I", "I;16", "F"):
            with self.assertRaisesRegex(ValueError, "8-bit"):
                open_rgb(Image.new(mode, (3, 5)))
        path = self.root / "16.png"
        Image.new("I;16", (3, 5)).save(path)
        with self.assertRaisesRegex(ValueError, "8-bit"):
            predict(Crops(), path)
        with patch.object(Image, "MAX_IMAGE_PIXELS", 8), self.assertRaisesRegex(ValueError, "pixel limit"):
            predict(Crops(), self.source)

    def test_no_truncation_through_alias_or_late_race(self):
        original = self.source.read_bytes()
        result = predict(Crops(), self.source)
        alias = self.root / "hardlink.jpg"
        os.link(self.source, alias)
        link = self.root / "symlink.jpg"
        link.symlink_to(self.source)
        for path in (alias, link, self.root / "SOURCE.JPG"):
            with self.assertRaises(ValueError):
                result.save_overlay(path)
        self.assertEqual(self.source.read_bytes(), original)
        result.save_json(self.root / "out.json")
        with self.assertRaises(FileExistsError):
            result.save_json(self.root / "out.json")
        target = self.root / "later.png"
        with self.assertRaises(FileExistsError):
            with stage_outputs(json=self.root / "first.json", overlay=target) as staged:
                staged["json"].write_text("{}")
                target.write_bytes(b"other writer")
        self.assertFalse((self.root / "first.json").exists())
        self.assertEqual(target.read_bytes(), b"other writer")
        self.assertFalse(list(self.root.glob(".vv-*")))

    def test_cli_preflight_before_loading_weights(self):
        for suffix in ("unsupported", "png"):
            dest = self.root / "output.json"
            overlay = self.root / ("overlay." + suffix)
            if suffix == "png":
                overlay.write_bytes(b"old")
            proc = subprocess.run([sys.executable, "-m", "volokitin_vision.cli", "predict",
                                   str(self.source), "--adapter", "does-not-exist",
                                   "--json", str(dest), "--overlay", str(overlay)], capture_output=True)
            self.assertEqual(proc.returncode, 1)
            self.assertNotIn(b"Unknown or ambiguous", proc.stderr)
            self.assertNotIn(b"Traceback", proc.stderr)
            self.assertFalse(dest.exists())

    def test_adapter_registration_and_stdout(self):
        def factory(**kwargs):
            print("model initialization")
            return Crops()

        register_adapter("cli-test", factory)
        with self.assertRaises(ValueError):
            register_adapter("cli-test", factory)
        self.assertIsInstance(load_model("cli-test").adapter, Crops)
        from volokitin_vision.cli import main
        with patch.object(sys, "argv", ["vv", "predict", str(self.source), "--adapter", "cli-test"]), \
                patch.object(sys, "stdout", io.StringIO()) as out, patch.object(sys, "stderr", io.StringIO()) as err:
            main()
        self.assertEqual(json.loads(out.getvalue())["backend"], "test")
        self.assertIn("model initialization", err.getvalue())


class EvaluationTests(unittest.TestCase):
    def test_height_area_topk_and_undefined(self):
        small = (0, 0, 16, 16)
        large = (20, 20, 52, 52)
        truth = {1: [(1, small), (1, large)]}
        def box(xyxy, score):
            return Detection(1, "person", score, xyxy, 0, (0, 0, 64, 64))
        predictions = {1: [box(large, .7), box(small, .8)]}
        ap = average_precision(truth, predictions, Crops.categories)
        self.assertEqual(ap["ap"], 1.)
        self.assertEqual(ap["ap_by_height"]["16-32"], 1.)
        self.assertIsNone(ap["ap_by_height"]["0-16"])
        limited = average_precision(truth, predictions, Crops.categories, max_detections=1)
        self.assertAlmostEqual(limited["ap"], 51 / 101)
        self.assertEqual(limited["ap_small"], 1.)
        self.assertEqual(limited["ap_by_height"]["32-64"], 0.)
        rows = metrics(truth, {1: []}, Crops.categories)["classes"]
        self.assertIsNone(rows["bike"]["recall"])
        self.assertIsNone(rows["person"]["precision"])
        self.assertEqual(rows["person"]["recall"], 0)


@unittest.skipUnless(os.environ.get("VV_FLOORBALL") and os.environ.get("VV_WEIGHTS"), "Local UVG-VCM v1.1 fixture")
class FloorballRegression(unittest.TestCase):
    def test_first_frame(self):
        directory = Path(os.environ["VV_FLOORBALL"])
        labels = json.loads((directory / "FloorballGame_annotations.json").read_text())["1"]
        truth = {1: [(1, (r["x_min"]*3840, r["y_min"]*2160, r["x_max"]*3840, r["y_max"]*2160))
                     for r in labels if r["class_name"] == "person" and not r["iscrowd"]]}
        proc = subprocess.run([sys.executable, "-m", "volokitin_vision.cli", "predict",
                               str(directory / "frame1.png"), "--classes", "person",
                               "--weights", os.environ["VV_WEIGHTS"], "--device", os.getenv("VV_DEVICE", "cpu")],
                              capture_output=True, check=True)
        result = json.loads(proc.stdout)
        boxes = [Detection(**d) for d in result["detections"]]
        counts = metrics(truth, {1: boxes}, Crops.categories)["classes"]["person"]
        self.assertEqual(counts["tp"], 5)
        self.assertLessEqual(counts["fp"], 1)
