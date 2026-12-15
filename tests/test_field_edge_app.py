"""Portable VV Field Edge app checks without external weights or datasets."""

import hashlib
import json
import tempfile
import unittest
from importlib.util import find_spec
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image

from volokitin_vision.detectors import Category


@unittest.skipUnless(
    find_spec("torch") and find_spec("torchvision"), "Requires Field dependencies"
)
class EdgeAppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tools import field_edge_app, pack_field_edge

        cls.app = field_edge_app
        cls.pack = pack_field_edge

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_check_values_dtype_class_ids_and_recipe(self):
        one = self.app.torch.ones(2)
        ref = {
            "state": {"weight": one},
            "category_ids": [1, 13],
            "recipe": {"quality": 1.0},
        }
        self.pack.verify_parent(dict(ref), ref)
        for changes in (
            {"state": {"weight": one + 1}},
            {"state": {"weight": one.double()}},
            {"state": {"bias": one}},
            {"category_ids": [1, 2]},
            {"recipe": {"quality": 0.5}},
        ):
            with self.assertRaises(ValueError):
                self.pack.verify_parent(ref | changes, ref)

    def test_reject_modified_payload_before_deserialization(self):
        file = BytesIO()
        with ZipFile(file, "w") as z:
            z.writestr("weights.bin", b"unknown")
        with patch.object(self.app, "extract") as extract:
            with self.assertRaisesRegex(ValueError, "Changed weights"):
                self.app.load(file, "cpu")
            extract.assert_not_called()

    def test_deterministic_zip_contains_only_local_sources_and_selected_data(self):
        foreign = self.root / "foreign.zip"
        with ZipFile(foreign, "w") as z:
            z.writestr("__main__.py", b"raise RuntimeError('external code')")
        with self.assertRaises(ValueError):
            self.pack.archive_data(foreign, foreign)
        data = {"weights.bin": b"payload", "head.pt": b"head"}
        a, b = self.root / "a.pyz", self.root / "b.pyz"
        with patch.object(self.pack, "archive_data", return_value=data):
            info = self.pack.build(foreign, foreign, a)
            self.assertEqual(info, self.pack.build(foreign, foreign, b))
            with self.assertRaises(ValueError):
                self.pack.build(foreign, foreign, a)
        self.assertEqual(a.read_bytes(), b.read_bytes())
        self.assertEqual(info[1], hashlib.sha256(a.read_bytes()).hexdigest())
        with ZipFile(a) as z:
            self.assertEqual(z.read("weights.bin"), data["weights.bin"])
            self.assertEqual(z.read("head.pt"), data["head.pt"])
            self.assertNotIn("parent.pt", z.namelist())
            self.assertNotIn(b"external code", z.read("__main__.py"))
            self.assertNotIn(b"def train(", z.read("benchmarks/field_edge_study.py"))
            self.assertNotIn(b"def quantize(", z.read("tools/pack_field32.py"))
            for key in z.namelist():
                if key.endswith(".py"):
                    compile(z.read(key), key, "exec")

    def test_whole_and_tiled_filter_and_preserve_existing_output(self):
        image = self.root / "input.jpg"
        Image.new("RGB", (960, 400)).save(image)
        model = SimpleNamespace(
            parent=SimpleNamespace(
                device="cpu",
                categories=(Category(1, "person", 0), Category(3, "car", 1)),
            ),
            synchronize=lambda: None,
            params=5,
            kind="context",
            mode="joint",
            predict_frame=lambda *_: np.array(
                [[10, 10, 40, 50, 0, 0.8], [60, 10, 90, 50, 1, 0.7]], np.float32
            ),
        )
        for mode, detail, views in [(True, 640, 1), (False, 640, 3), (False, 448, 4)]:
            out = self.root / f"{mode}-{detail}"
            args = (None, image, out, "cpu", ["person"], 0.25, 1, mode, detail)
            with patch.object(self.app, "load", return_value=model) as load:
                report = self.app.run(*args)
                with self.assertRaises(FileExistsError):
                    self.app.run(*args)
                load.assert_called_once()
            self.assertEqual(report["views"], views)
            self.assertEqual(report, json.loads((out / "summary.json").read_bytes()))
            preds = json.loads((out / "predictions.json").read_bytes())
            self.assertEqual({d["name"] for d in preds["detections"]}, {"person"})
            with Image.open(out / "overlay.jpg") as overlay:
                self.assertEqual(overlay.size, (960, 400))
