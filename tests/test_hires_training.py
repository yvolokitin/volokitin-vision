"""Check class maps and complete-frame matching with no downloads."""
from dataclasses import asdict
import unittest

from volokitin_vision.detectors import Category, Detection
from volokitin_vision.detectors.rfdetr import validate_checkpoint
from volokitin_vision.evaluation import metrics


class TrainingTests(unittest.TestCase):
    categories = (Category(7, "custom A", 0), Category(42, "custom B", 1))

    def test_invalid_maps_never_fall_back_to_coco(self):
        data = dict(format="vv-hires/1", backend="RF-DETR Small", rfdetr="1.13.2",
                    state_dict={}, categories=[asdict(c) for c in self.categories])
        self.assertEqual(validate_checkpoint(data), self.categories)
        for key in data:
            with self.assertRaises(ValueError):
                validate_checkpoint({k: v for k, v in data.items() if k != key})
        for entry in ({"head_index": True}, {"name": "custom A"}, {"category_id": 7}, {"head_index": 3}):
            with self.assertRaises(ValueError):
                validate_checkpoint({**data, "categories": [data["categories"][0], data["categories"][1] | entry]})
        for settings in (None, "bad", {"tile_size": 0}, {"overlap": 1024}, {"input_size": 255}):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                validate_checkpoint({**data, "settings": settings})

    def test_v2_requires_explicit_grid_and_input_size(self):
        data = dict(format="vv-hires/2", backend="RF-DETR Small", rfdetr="1.13.2",
                    state_dict={}, categories=[asdict(c) for c in self.categories])
        settings = dict(input_size=512, tile_size=768, overlap=64)
        self.assertEqual(validate_checkpoint(dict(data, settings=settings)), self.categories)
        for key in settings:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "Missing"):
                validate_checkpoint(dict(data, settings={k: v for k, v in settings.items() if k != key}))

    def test_metrics_one_to_one_by_class(self):
        box = (0, 0, 30, 30)
        det = Detection(42, "custom B", 0.8, box, 0, box)
        truth = {99: [(42, box), (7, box)], 100: []}
        counts = metrics(truth, {99: [det, det], 100: [det]}, self.categories)["classes"]
        self.assertEqual(counts["custom A"]["fn"], 1)
        self.assertEqual(counts["custom B"]["tp"], 1)
        self.assertEqual(counts["custom B"]["fp"], 2)
        with self.assertRaises(ValueError):
            metrics(truth, {99: []}, self.categories)
