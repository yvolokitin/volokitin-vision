"""VV Field v0.6.0 identity and its own default cutoff. No real weights."""
import json
import unittest
import warnings
from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from volokitin_vision import load_model
from volokitin_vision.detectors import Prediction
from volokitin_vision.evaluation import evaluate

PIN = "e7f576aafe66c36573584e6db442c03fce9556a310557c1a1b180e931a0aec24"
BOX = (1, 1, 3, 3)


@unittest.skipUnless(find_spec("torch") and find_spec("torchvision"), "Install field extra")
class Field060ReleaseTests(unittest.TestCase):
    def setUp(self):
        import torch

        from volokitin_vision.detectors import field
        from volokitin_vision.detectors.field import v04

        self.field, self.v04 = field, v04
        self.record = dict(format="vv-field-0.4.0", version="0.4.0", categories=[(1, "person")], state={})
        for patcher in (
            patch.object(v04, "FieldNet", return_value=torch.nn.Identity()),
            patch.object(v04, "load_state", side_effect=lambda net, state: net),
            # One box at each cutoff and one between them. A cutoff is exclusive.
            patch.object(v04.FieldDetector, "predict_batch",
                         side_effect=lambda images, score, **_: [[Prediction(0, s, BOX) for s in (0.9, 0.283, 0.26, 0.25)]
                                                                 for _ in images]),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.image = Image.new("RGB", (4, 4))

    def model(self, digest, name="model.pt"):
        with patch.object(self.field, "_read_checkpoint", return_value=(self.record, digest)):
            return load_model("field", device="cpu", checkpoint=name)

    def test_identity_and_cutoff_follow_the_digest(self):
        self.assertEqual(self.v04.V060_WEIGHTS, PIN)
        self.assertEqual(self.v04.CUTOFFS, {PIN: 0.283})
        for digest, version, cutoff, kept in (
            (PIN, "0.6.0", 0.283, [0.9]),
            (self.v04.V050_WEIGHTS, "0.5.0", 0.25, [0.9, 0.283, 0.26]),
            (self.v04.V040_WEIGHTS, "0.4.0", 0.25, [0.9, 0.283, 0.26]),
            ("a" * 64, "custom", 0.25, [0.9, 0.283, 0.26]),
        ):
            with self.subTest(version=version):
                model = self.model(digest)
                self.assertEqual((model.adapter.version, model.adapter.default_score), (version, cutoff))
                self.assertIs(model.adapter.info["verified_release"], version != "custom")
                for options in ({}, {"score": None}):
                    result = model.predict(self.image, **options)
                    self.assertEqual(result.stats["score"], cutoff)
                    self.assertEqual([d.score for d in result.detections], kept)
                # An explicit score wins, zero included.
                self.assertEqual(len(model.predict(self.image, score=0.25).detections), 3)
                self.assertEqual(len(model.predict(self.image, score=0).detections), 4)

    def test_other_bytes_under_the_release_name_are_custom(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.assertEqual(self.model(PIN, "VV-Field-v0.6.0.pt").adapter.version, "0.6.0")
            self.assertEqual(caught, [])
            model = self.model("b" * 64, "VV-Field-v0.6.0.pt")
        self.assertEqual((model.adapter.version, model.adapter.default_score), ("custom", 0.25))
        self.assertEqual(len(caught), 1)
        self.assertIn("is not a published file, not VV Field v0.6.0", str(caught[0].message))

    def test_evaluation_uses_the_cutoff_of_the_model(self):
        for digest, options, cutoff, extra in (
            (PIN, {}, 0.283, 0),
            (PIN, {"score": 0.25}, 0.25, 2),
            (self.v04.V050_WEIGHTS, {}, 0.25, 2),
        ):
            with self.subTest(cutoff=cutoff, options=options):
                model = self.model(digest)
                frame = SimpleNamespace(image_id=1, path=self.image, boxes=[(1, BOX)])
                data = SimpleNamespace(categories=model.categories, valid=[frame])
                for ap in (False, True):
                    report = evaluate(model, data, ap=ap, **options)
                    self.assertEqual(report["score_exclusive"], cutoff)
                    counts = report["classes"]["person"]
                    self.assertEqual((counts["tp"], counts["fp"]), (1, extra))

    def test_command_line_uses_the_cutoff_of_the_model(self):
        from volokitin_vision import cli

        with TemporaryDirectory() as tmp:
            image, weights = Path(tmp) / "frame.png", Path(tmp) / "sample.pt"
            self.image.save(image)
            weights.touch()
            for digest, flags, cutoff, count in (
                (PIN, [], 0.283, 1),
                (PIN, ["--score", "0.25"], 0.25, 3),
                (self.v04.V050_WEIGHTS, [], 0.25, 3),
            ):
                argv = ["volokitin-vision", "predict", str(image), "--adapter", "field", "--device", "cpu",
                        "--checkpoint", str(weights), *flags]
                with (
                    self.subTest(cutoff=cutoff, flags=flags),
                    patch.object(self.field, "_read_checkpoint", return_value=(self.record, digest)),
                    patch("sys.argv", argv),
                    redirect_stdout(StringIO()) as stdout,
                ):
                    cli.main()
                    data = json.loads(stdout.getvalue())
                    self.assertEqual(data["stats"]["score"], cutoff)
                    self.assertEqual(len(data["detections"]), count)


if __name__ == "__main__":
    unittest.main()
