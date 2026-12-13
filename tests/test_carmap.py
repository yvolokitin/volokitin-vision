"""Guard the opt-in boundary between Songdo and the general detector."""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from volokitin_vision.models.carmap import VVCarMap


class CarMapProfileTests(unittest.TestCase):
    def test_unrelated_checkpoint_rejected_before_torch_load(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "selector.pt"
            path.write_bytes(b"wrong selector")
            with self.assertRaisesRegex(ValueError, "m4-selector108"):
                VVCarMap(path)

    def test_frozen_profile_only(self):
        fake = object()
        with TemporaryDirectory() as root:
            path = Path(root) / "fixture.pt"
            path.write_bytes(b"fixture")
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            with patch("volokitin_vision.models.carmap.SELECTOR_SHA256", sha), \
                    patch("vv.selector.load_weights", return_value=fake):
                model = VVCarMap(path)
        detector = SimpleNamespace(class_names=["person", "bicycle", "car"] + ["other"] * 77)
        with self.assertRaisesRegex(ValueError, "3840"):
            model.detect_car4k(detector, Image.new("L", (8, 8)))
        frame = Image.new("L", (2160, 3840))
        with self.assertRaisesRegex(ValueError, "COCO"):
            model.detect_car4k(SimpleNamespace(class_names=["car"]), frame)
        expected = np.empty((0, 5))
        with patch("vv.inference04b.detect", return_value=(expected, 1408, [], [6])) as detect:
            self.assertIs(model.detect_car4k(detector, frame), expected)
        args = detect.call_args.args
        self.assertEqual(args[:2], (detector, fake))
        self.assertEqual(args[2].mode, "RGB")
        self.assertEqual(args[3:], ("six_support_edge_thread", 8))
