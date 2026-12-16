"""CLI export, operating point and failure-path regressions using no model downloads."""
from io import StringIO
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from volokitin_vision import __version__, cli
from volokitin_vision.detectors import Category, Detection
from volokitin_vision.detectors.rfdetr import RFSmall
from volokitin_vision.evaluation import evaluate
from volokitin_vision.export import Result


class CliRegressionTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.source = self.root / "source.png"
        Image.new("RGB", (20, 20)).save(self.source)
        self.result = Result("stub", "1", "cpu", 20, 20, [], {}, [], self.source)
        self.load = self.enterContext(patch.object(cli, "load_model"))
        self.load.return_value.predict.return_value = self.result
        self.out = self.enterContext(patch.object(sys, "stdout", StringIO()))
        self.err = self.enterContext(patch.object(sys, "stderr", StringIO()))

    def predict(self, *args):
        with patch.object(sys, "argv", ["volokitin-vision", "predict", str(self.source), *map(str, args)]):
            cli.main()

    def test_missing_field_dependencies_recommend_the_source_extra(self):
        self.load.side_effect = ImportError("torch unavailable")
        with self.assertRaises(SystemExit) as exc:
            self.predict("--adapter", "field")
        self.assertEqual(exc.exception.code, 1)
        self.assertIn("python -m pip install -e '.[field]'", self.err.getvalue())

    def test_overlay_failure_keeps_structured_outputs(self):
        dest, coco, preview = (self.root / p for p in ("prediction.json", "coco.json", "preview.png"))
        Image.new("RGB", (8, 8)).save(self.source)
        with self.assertRaises(SystemExit) as exc:
            self.predict("--json", dest, "--overlay", preview, "--coco", coco, "--image-id", 0)
        self.assertEqual(exc.exception.code, 1)
        self.assertIn("dimensions changed", self.err.getvalue())
        self.assertEqual(json.loads(dest.read_bytes())["width"], 20)
        self.assertEqual(json.loads(coco.read_bytes()), [])
        self.assertEqual(json.loads(self.out.getvalue()), {"json": str(dest)})
        self.assertFalse(preview.exists())
        self.assertFalse(list(self.root.glob(".vv-*")))

    def test_no_partial_overlay_and_stdout_survives_encoder_error(self):
        def partial(image, path, **options):
            path.write_bytes(b"partial")
            raise OSError("encoder failed")
        with patch.object(Image.Image, "save", partial), self.assertRaises(SystemExit):
            self.predict("--overlay", self.root / "preview.png")
        self.assertEqual(json.loads(self.out.getvalue())["backend"], "stub")
        self.assertIn("encoder failed", self.err.getvalue())
        self.assertEqual(list(self.root.iterdir()), [self.source])

    def test_escaped_json_response_supports_ascii_terminals(self):
        path = self.root / "результат.json"
        self.predict("--json", path)
        self.assertEqual(json.loads(self.out.getvalue().encode("ascii")), {"json": str(path)})
        self.assertTrue(path.is_file())

    def test_dash_is_stdout_for_predict_and_evaluate(self):
        for action in (["predict", "source.png"], ["evaluate", "--dataset", "dataset"]):
            with self.subTest(action=action):
                proc = subprocess.run([sys.executable, "-c", """
import os, sys
from unittest.mock import Mock
from volokitin_vision import cli
os.chdir(sys.argv.pop(1))
cli.load_model = Mock()
cli.load_model.return_value.predict.return_value.to_dict.return_value = {"id": 8}
cli.load_model.return_value.evaluate.return_value = {"id": 8}
cli.main()
""", str(self.root), *action, "--json", "-"], capture_output=True, check=True)
                self.assertEqual(json.loads(proc.stdout), {"id": 8})
                self.assertFalse((self.root / "-").exists())

    def test_unsupported_output_options_fail_before_model_load(self):
        for flags in (("--image-id", "0"), ("--coco", "out"), ("--overlay", "-"),
                      ("--coco", "-", "--image-id", "1"), ("--mode", "whole", "--tile-size", "640"),
                      ("--mode", "whole", "--overlap", "0")):
            with self.subTest(flags=flags), self.assertRaises(SystemExit) as exc:
                self.predict(*flags)
            self.assertEqual(exc.exception.code, 2)
        self.load.assert_not_called()
        for image_id in (None, "1", True, 1.5):
            with self.assertRaises(ValueError):
                self.result.save_coco(self.root / "out.json", image_id)

    def test_destination_basename_checked_before_loading(self):
        link = os.link

        def filesystem(src, dest):
            if dest.name == "bad.json":
                self.assertNotEqual(dest.parent, self.root)
                raise OSError("illegal file name")
            link(src, dest)

        with patch("os.link", side_effect=filesystem), self.assertRaises(SystemExit):
            self.predict("--json", self.root / "valid.json", "--coco", self.root / "bad.json", "--image-id", 1)
        self.load.assert_not_called()
        self.assertIn("illegal file name", self.err.getvalue())
        self.assertEqual(list(self.root.iterdir()), [self.source])

    def test_nested_output_names_rejected_before_creating_directories(self):
        for dest, preview in (("x.png/out.json", "x.png"), ("y.json", "y.json/out.png"),
                              ("OTHER.png/sub/out.json", "other.png")):
            with self.subTest(dest=dest, preview=preview), self.assertRaises(SystemExit) as exc:
                self.predict("--json", self.root / dest, "--overlay", self.root / preview)
            self.assertEqual(exc.exception.code, 2)
            self.load.assert_not_called()
            self.assertEqual(list(self.root.iterdir()), [self.source])

    @unittest.skipUnless(os.name == "posix", "POSIX signals")
    def test_termination_unwinds_private_staging(self):
        for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
            with self.subTest(sig=sig):
                proc = subprocess.run([sys.executable, "-c", """
import os, signal, sys
from volokitin_vision import cli
os.chdir(sys.argv.pop(1))
sig = int(sys.argv.pop(1))
signal.signal(sig, signal.default_int_handler if sig == signal.SIGINT else signal.SIG_DFL)
cli.load_model = lambda *a, **k: os.kill(os.getpid(), sig)
cli.main()
""", str(self.root), str(int(sig)), "predict", str(self.source), "--json", "out.json", "--overlay", "preview.jpg"],
                                      capture_output=True, timeout=30)
                self.assertEqual(proc.returncode, 128 + sig, proc.stderr)
                self.assertNotIn(b"Traceback", proc.stderr)
                self.assertEqual(list(self.root.iterdir()), [self.source])

    def test_corrupt_weights_errors_but_not_device_failure_are_normalized(self):
        factory = Mock()
        modules = {"rfdetr": SimpleNamespace(RFDETRSmall=factory),
                   "rfdetr.assets.coco_classes": SimpleNamespace(COCO_CLASSES={})}
        with (patch.dict(sys.modules, modules),
              patch("volokitin_vision.detectors.rfdetr.resolve_device", return_value="cpu"),
              patch("volokitin_vision.detectors.rfdetr.version", return_value="1.13.2")):
            truncated = self.root / "truncated.pth"
            truncated.write_bytes(b"PK\x03\x04" + bytes(8192))
            with self.assertRaisesRegex(ValueError, "--checkpoint"):
                RFSmall(weights=truncated)
            factory.assert_not_called()
            for error in (RuntimeError("Failed to safely load checkpoint. Try trust=True"),
                          ValueError("The checkpoint appears to be in Lightning format")):
                factory.side_effect = error
                with self.assertRaisesRegex(ValueError, "--checkpoint") as exc:
                    RFSmall(weights=self.source)
                self.assertNotIn("trust=", str(exc.exception))
            factory.side_effect = RuntimeError("CUDA out of memory")
            with self.assertRaisesRegex(RuntimeError, "CUDA out of memory"):
                RFSmall(weights=self.source)


class OperatingPointTests(unittest.TestCase):
    def test_sweep_uses_all_scores_but_counts_use_operating_threshold(self):
        categories = (Category(1, "person", 0),)
        box = (0, 0, 8, 8)
        frame = SimpleNamespace(image_id=1, path="frame", boxes=[(1, box)])
        dataset = SimpleNamespace(categories=categories, valid=[frame])
        detections = [Detection(1, "person", .25, box, 0, (0, 0, 20, 20)),
                      Detection(1, "person", .1, (10, 10, 20, 20), 0, (0, 0, 20, 20))]
        model = SimpleNamespace(categories=categories, adapter=SimpleNamespace(weights_sha256="hash"),
                                predict=Mock(return_value=SimpleNamespace(detections=detections)))
        for kwargs, expected in (({}, (0, 0, 1)), ({"score": .1}, (1, 0, 0)), ({"score": 0.}, (1, 1, 0))):
            with self.subTest(options=kwargs):
                plain = evaluate(model, dataset, **kwargs)
                model.predict.reset_mock()
                report = evaluate(model, dataset, ap=True, **kwargs)
                model.predict.assert_called_once_with("frame", classes=["person"], score=0.)
                self.assertEqual(report["classes"], plain["classes"])
                self.assertEqual(report["package_version"], __version__)
                self.assertEqual(report["weights_sha256"], "hash")
                counts = report["classes"]["person"]
                self.assertEqual(tuple(counts[key] for key in ("tp", "fp", "fn")), expected)
                self.assertEqual(report["score_exclusive"], kwargs.get("score", .25))
                self.assertEqual(report["average_precision"]["score_exclusive"], 0.)
                self.assertEqual(report["average_precision"]["ap"], 1.)
        with self.assertRaisesRegex(ValueError, "score"):
            evaluate(model, dataset, score=1.1, ap=True)
