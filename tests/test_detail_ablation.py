"""One fixed person detector, three budgets and the same complete frames."""
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from benchmarks.detail_ablation import evaluate, fit, summarize
from volokitin_vision.datasets import Dataset, Frame
from volokitin_vision.datasets.coco import pixel_digest
from volokitin_vision.detectors import Category, Detection


def frame(root, index, split):
    rgb = Image.new("RGB", (192, 192), (index, 0, 0))
    path = root / f"{index}.png"
    rgb.save(path)
    return Frame(path, index, 192, 192, ((1, (4, 4, 14, 14)),), (index,),
                 (("group_id", split),), pixel_digest(rgb))


def person(score, hit):
    return Detection(1, "person", score, (4, 4, 14, 14) if hit else (20, 20, 30, 30),
                     0, (0, 0, 192, 192))


class DetailAblationTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.data = Dataset(self.root, (Category(1, "person", 0),),
                            (frame(self.root, 1, "train"),),
                            (frame(self.root, 2, "valid"), frame(self.root, 3, "valid")))

    def test_equal_false_scores_do_not_split_at_fp_cap(self):
        pred = {2: [person(.9, True), person(.4, False)],
                3: [person(.4, False), person(.25, True)]}
        metrics = summarize(self.data, pred)
        fixed = metrics["fixed"]
        self.assertEqual((fixed["tp"], fixed["fp"], fixed["fn"]), (1, 2, 1))
        limited = metrics["matched"]
        self.assertEqual(limited["score_exclusive"], .4)
        self.assertEqual((limited["small_tp"], limited["small_gt"], limited["fp"]), (1, 2, 0))
        self.assertEqual(metrics["average_precision"]["max_detections"], 500)
        self.assertGreater(metrics["average_precision"]["ap_small"], .7)

    def test_missing_frame_cannot_silently_change_the_denominator(self):
        with self.assertRaises(ValueError):
            summarize(self.data, {2: []})

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Requires CPU torch")
    def test_checkpoint_round_trip_and_refined_tile_count(self):
        import torch

        training, output = self.root / "train", self.root / "run"
        with torch.random.fork_rng(devices=[]):
            fit(self.data.train, training, epochs=1)
        receipt = json.loads((training / "train.json").read_text())
        changed = replace(self.data, train=(replace(self.data.train[0], boxes=()),))
        with self.assertRaisesRegex(ValueError, "Training data changed"):
            evaluate(changed, training, output)
        results = evaluate(self.data, training, output)
        self.assertEqual(set(results), {"detail-0", "detail-25", "detail-100"})
        for name, tiles in (("detail-0", 0), ("detail-25", 1), ("detail-100", 4)):
            self.assertEqual(results[name]["fixed"]["gt"], 2)
            records = (output / name / "frames.jsonl").read_text().splitlines()
            self.assertEqual(len(records), 2)
            for record in map(json.loads, records):
                self.assertEqual(record["weights_sha256"], receipt["weights_sha256"])
                self.assertEqual(record["stats"]["internal_tiles"], 4)
                self.assertEqual(len(record["stats"]["refined"]), tiles)
