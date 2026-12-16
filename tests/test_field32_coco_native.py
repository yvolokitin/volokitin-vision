"""Use the public model API with a small deterministic native detector."""

import hashlib
import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from benchmarks import evidence31
from benchmarks import field32_coco_native as bench
from volokitin_vision import Model
from volokitin_vision.datasets.coco import Dataset, Frame, pixel_digest
from volokitin_vision.detectors import Category, Prediction
from volokitin_vision.detectors.rfdetr.classes import COCO

FIRST = (1, 2, 11, 12)
SECOND = (14, 2, 24, 12)


class Stub:
    backend, version, device, dtype = "VV Field", "1", "cpu", "float32"
    step, max_detections, person = 13, 500, False
    net = SimpleNamespace(parameters=lambda: [SimpleNamespace(numel=lambda: 17)])
    categories = tuple(Category(c.category_id, c.name, i) for i, c in enumerate(COCO))

    def __init__(self, checkpoint):
        self.recipe = {"views": [[1.0, 0]]}
        self.weights_sha256 = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        self.calls = []
        self.predictions = [
            Prediction(1, 0.99, (1, 15, 11, 25)),  # bicycle
            Prediction(0, 0.75, FIRST),
            Prediction(0, 0.25, SECOND),
        ]

    def synchronize(self):
        pass

    def predict_frame(self, image, score):
        self.calls.append((image.size, score))
        return self.predictions


class NativeCocoTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.args = SimpleNamespace(
            checkpoint=root / "model.pt", data=root, output=root / "run", device="cpu"
        )
        self.args.checkpoint.write_bytes(b"test checkpoint")
        self.adapter = Stub(self.args.checkpoint)
        image = Image.new("RGB", (32, 32))
        path = root / "frame.png"
        image.save(path)
        frame = Frame(
            path,
            4,
            32,
            32,
            ((1, FIRST), (1, SECOND)),
            (11, 12),
            (("group_id", "a"),),
            pixel_digest(image),
        )
        self.datasets = {
            domain: Dataset(root, (Category(1, "person", 0),), (), (frame,))
            for domain in evidence31.DOMAINS
        }

    def evaluate(self):
        with (
            patch.object(bench, "load_model", return_value=Model(self.adapter)) as load,
            patch.object(evidence31, "cohorts", return_value=self.datasets) as data,
            redirect_stdout(io.StringIO()),
        ):
            bench.run(self.args)
        load.assert_called_once_with(
            "field", checkpoint=self.args.checkpoint, device="cpu"
        )
        data.assert_called_once_with(self.args.data)

    def test_only_person_after_native_prediction_and_replay(self):
        self.evaluate()
        self.assertEqual(self.adapter.calls, [((32, 32), 0.0)] * 3)
        folder = self.args.output
        plan = json.loads((folder / "plan.json").read_bytes())
        report = json.loads((folder / "report.json").read_bytes())
        raw = (folder / "predictions.bin").read_bytes()
        self.assertEqual({key: report[key] for key in plan}, plan)
        self.assertEqual(plan["sha256"], self.adapter.weights_sha256)
        self.assertEqual(plan["parameters"], 17)
        self.assertEqual(report["predictions_sha256"], hashlib.sha256(raw).hexdigest())
        self.assertEqual(report["native"], evidence31.summarize(self.datasets, raw))
        for domain, rows in evidence31.unpack(self.datasets, raw).items():
            self.assertEqual([d.score for d in rows[4]], [0.75, 0.25])
            self.assertEqual(len(report["seconds"][domain]), 1)
            metrics = report["native"][domain]
            self.assertAlmostEqual(metrics["ap"], 1.0)
            fixed = metrics["fixed"]
            self.assertEqual(fixed["score_exclusive"], 0.25)
            self.assertEqual((fixed["tp"], fixed["fp"], fixed["fn"]), (1, 0, 1))
        with self.assertRaises(FileExistsError):
            self.evaluate()

    def test_rejects_non_coco_person_merge_and_relabelled_heads(self):
        model = Model(self.adapter)
        cats = self.adapter.categories
        for changes in (
            {"person": True},
            {"categories": cats[:1]},
            {"categories": (Category(2, "person", 0), *cats[1:])},
            {"categories": (cats[0], Category(2, "people", 1), *cats[2:])},
            {"dtype": "float16"},
            {"max_detections": 100},
        ):
            with patch.multiple(self.adapter, **changes), self.assertRaises(ValueError):
                bench.manifest(model)
        self.assertEqual(self.adapter.calls, [])

    def test_rejects_over_budget_even_if_no_person_would_survive(self):
        self.adapter.predictions = [self.adapter.predictions[0]] * 501
        with self.assertRaisesRegex(ValueError, "native output"):
            self.evaluate()
        self.assertFalse((self.args.output / "report.json").exists())

    def test_changed_checkpoint_cannot_produce_a_report(self):
        self.args.checkpoint.write_bytes(b"different checkpoint")
        with self.assertRaisesRegex(ValueError, "checkpoint changed"):
            self.evaluate()
        self.assertFalse((self.args.output / "report.json").exists())

    def test_checkpoint_from_a_symlinked_model_cache(self):
        link = self.args.checkpoint.with_name("cached.pt")
        link.symlink_to(self.args.checkpoint)
        self.args.checkpoint = link
        self.evaluate()
        report = json.loads((self.args.output / "report.json").read_bytes())
        self.assertEqual(report["sha256"], self.adapter.weights_sha256)
