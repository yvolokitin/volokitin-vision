"""Budget, geometry, target isolation and optional PyTorch checks."""
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from benchmarks.collect import collect
from benchmarks.pilot05 import counts, cutoff, gains, run
from benchmarks.selection import WindowScorer, features, labels, merge, train
from volokitin_vision.datasets import load_dataset
from volokitin_vision.detectors import Category, Detection, Prediction
from volokitin_vision.inference import predict


class ReplayTests(unittest.TestCase):
    def test_equal_scores_are_not_split_at_cap(self):
        rows = [dict(fp=[0.6, 0.6], hits=[(1, .6)], gt=[(1, 200, 16)]),
                dict(fp=[], hits=[], gt=[])]
        self.assertEqual(cutoff(rows), 0.6)
        self.assertEqual(counts(rows, .6)["tp"], 0)
        self.assertEqual(counts(rows, .6)["fp"], 0)
        self.assertEqual(cutoff(rows, 1), .01)
        self.assertEqual(counts(rows, .25)["height_tp_gt"][1], [1, 1])
        self.assertIsNone(counts(rows[1:], .25)["small_recall"])

    def test_same_id_on_different_frames_and_strict_small_boundary(self):
        a = dict(fp=[], hits=[(8, .8)], gt=[(8, 1024, 32)])
        b = dict(fp=[], hits=[], gt=[(8, 1023, 32)])
        before = [dict(a, image_id=1), dict(b, image_id=2)]
        after = [dict(b, image_id=1), dict(a, image_id=2)]
        self.assertEqual(gains(before, after), dict(gained=[(2, 8)], lost=[(1, 8)]))
        self.assertEqual(counts(before, .25)["small_gt"], 1)
        self.assertEqual(counts(before, .25)["small_tp"], 0)

    def test_three_distinct_targets_and_false_positive_cost(self):
        windows = [(0, 0, 100, 100), (100, 0, 200, 100)]
        truth = [(10, 10, 20, 20), (110, 10, 120, 20)]
        coarse = [Detection(1, "person", .9, truth[0], 0, (0, 0, 200, 100))]
        fine = [Detection(1, "person", .8, truth[1], 1, windows[1]),
                Detection(1, "person", .7, (130, 10, 140, 20), 1, windows[1])]
        self.assertEqual(labels(windows, truth, coarse, fine).tolist(), [[1, 0, -1], [1, 1, .5]])
        self.assertEqual(labels(windows, truth, coarse, fine, limit=1).tolist(), [[1, 0, -1], [1, 1, 0]])
        self.assertEqual(merge(windows, [1], coarse, fine), coarse + fine)
        self.assertEqual(merge(windows, [], coarse, fine), coarse)
        self.assertEqual(merge(windows, [0, 1], coarse, fine), fine)
        self.assertTrue(np.isfinite(features(windows, [0, 0], [])).all())

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch optional")
    def test_scorer_reload_and_constant_targets(self):
        x = features([(0, 0, 10, 10), (10, 0, 20, 10)], [0, 5], [])
        with self.assertRaisesRegex(ValueError, "Constant"):
            train(x, np.zeros(2), 17)
        scorer, loss = train(x, np.array([-.5, 1]), 17, steps=20)
        self.assertLess(loss[-1], loss[0])
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "gain.pt"
            scorer.save(path, "gain", 17)
            self.assertEqual(scorer.rank(x), WindowScorer.load(path).rank(x))


class Fake:
    categories = (Category(1, "person", 0),)
    device, dtype, backend, version = "cpu", "float32", "fixture", "1"
    weights_sha256 = "b" * 64
    max_detections = 4

    def __init__(self):
        self.adapter = self

    def synchronize(self):
        pass

    def predict(self, path, **kwargs):
        return predict(self, path, **kwargs)

    def predict_batch(self, images, score, *, input_size):
        return [[Prediction(0, .8, (1, 1, 8, 8))] for image in images]


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(TemporaryDirectory()))
        for i, split in enumerate(("train", "valid")):
            root = self.tmp / split
            root.mkdir()
            Image.new("RGB", (77, 32), (0, 0, i)).save(root / "frame.png")
            data = dict(categories=[dict(id=1, name="person")], images=[
                dict(id=1, file_name="frame.png", group_id=split, width=77, height=32)
            ], annotations=[dict(id=1, image_id=1, category_id=1, bbox=[1, 1, 7, 7])])
            (root / "_annotations.coco.json").write_text(json.dumps(data))
        config = json.loads((Path(__file__).parents[1] / "configs/pilot05.json").read_text())
        self.t, self.v = self.tmp / "t", self.tmp / "v"
        for name, out in (("train", self.t), ("valid", self.v)):
            collect(load_dataset(self.tmp), dict(config, split=name), out, Fake)

    def test_exact_summary_and_changed_capture_group(self):
        r = run(self.tmp, self.t, self.v, self.tmp / "result")
        self.assertEqual(r["results"]["coarse@25"]["fixed"]["small_tp"], 1)
        file = self.tmp / "valid/_annotations.coco.json"
        data = json.loads(file.read_text())
        data["images"][0]["group_id"] = "other"
        file.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "groups"):
            run(self.tmp, self.t, self.v, self.tmp / "retry")

    def test_impossible_geometry(self):
        file = self.v / "frames.jsonl"
        data = list(map(json.loads, file.read_text().splitlines()))
        row = next(r for r in data if r["method"] == "whole-960")
        for key in ("detections", "candidates"):
            row[key][0]["xyxy"][2] = 90
        file.write_text("".join(json.dumps(r)+"\n" for r in data))
        with self.assertRaisesRegex(ValueError, "candidate"):
            run(self.tmp, self.t, self.v, self.tmp / "retry")

    @unittest.skipUnless(importlib.util.find_spec("pycocotools"), "Optional COCO evaluator")
    def test_ap_reference(self):
        from benchmarks.pilot_ap import evaluate
        ap = evaluate(self.v)
        self.assertEqual(ap["small"], 1)
        self.assertAlmostEqual(ap["methods"]["whole-512"]["ap_small"], 1)
