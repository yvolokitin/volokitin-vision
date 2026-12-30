"""Public CLI and installed adapter contracts, with no ML runtime required."""
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

import volokitin_vision as vision
from volokitin_vision.cli import main
from volokitin_vision.detectors import Category, Prediction

ROOT = Path(__file__).resolve().parents[1]


class ReleaseTests(unittest.TestCase):
    def test_module_commands_and_legacy_wrapper(self):
        for module in ("volokitin_vision", "volokitin_vision.cli"):
            version = subprocess.check_output([sys.executable, "-m", module, "--version"], text=True)
            self.assertEqual(version.strip(), f"volokitin-vision {vision.__version__}")
        if sys.platform != "win32":
            env = dict(os.environ, PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"])
            rows = subprocess.check_output([ROOT / "compat/bin/vv", "classes"], env=env)
            self.assertEqual(len(json.loads(rows)), 80)

    def test_external_adapter_and_duplicate_entry_points(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(sys, "path", [tmp, *sys.path]):
            root = Path(tmp)
            for name in ("first", "second"):
                info = root / f"{name}-1.dist-info"
                info.mkdir()
                (info / "METADATA").write_text(f"Metadata-Version: 2.4\nName: {name}\nVersion: 1\n")
                entries = "[volokitin_vision.detectors]\nambiguous-test = missing:factory\n"
                if name == "first":
                    entries += f"external-test = {__name__}:Detector\n"
                (info / "entry_points.txt").write_text(entries)
            model = vision.load_model("external-test", device="cpu", checkpoint="custom.model")
            self.assertIsInstance(model, vision.Model)
            self.assertEqual(model.adapter.options, dict(device="cpu", checkpoint="custom.model", weights=None))
            result = model.predict(Image.new("RGB", (10, 8)), classes=["square"])
            self.assertEqual(result.stats["mode"], "native")
            self.assertEqual(result.detections[0].category_id, 42)
            self.assertEqual(result.to_dict()["package_version"], vision.__version__)
            with self.assertRaisesRegex(ValueError, "ambiguous"):
                vision.load_model("ambiguous-test")

    def test_external_adapter_with_unrelated_model_release(self):
        from types import SimpleNamespace
        from volokitin_vision.evaluation import evaluate

        class Vendor(Detector):
            def model_release(self):
                return {"name": "vendor"}

        adapter = Vendor()
        sample = SimpleNamespace(
            categories=adapter.categories,
            valid=[SimpleNamespace(image_id=1, path=Image.new("RGB", (10, 8)), boxes=())],
        )
        for attr in (adapter.model_release, "release-id"):
            with self.subTest(attr=type(attr).__name__), patch.object(adapter, "model_release", attr):
                result = evaluate(vision.Model(adapter), sample)
                self.assertEqual(result["classes"]["square"]["fp"], 1)
                self.assertNotIn("model_version", json.loads(json.dumps(result)))

    def test_missing_plugin_dependency_does_not_suggest_rf_detr(self):
        with (
            patch("volokitin_vision.cli.load_model", side_effect=ImportError("plugin dependency")),
            patch.object(sys, "argv", ["volokitin-vision", "classes", "--adapter", "custom"]),
            patch.object(sys, "stderr", StringIO()) as errors,
            self.assertRaises(SystemExit) as exc,
        ):
            main()
        self.assertEqual(exc.exception.code, 1)
        self.assertIn("plugin dependency", errors.getvalue())
        self.assertNotIn("rfdetr", errors.getvalue())


class Detector:
    categories = (Category(42, "square", 3),)
    device, backend, version = "cpu", "test", "1"

    def __init__(self, **options):
        self.options = options

    def synchronize(self):
        pass

    def predict_frame(self, image, score):
        return [Prediction(3, 0.9, (1, 2, 5, 6))]
