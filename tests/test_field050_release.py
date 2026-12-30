"""Model release identification and explicit v0.5.0 download. No real weights."""
import hashlib
from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import fetch_field
from volokitin_vision import load_model
from volokitin_vision.evaluation import evaluate


PIN = "86e751d89fc54ffe83d65a54ec24b325b9c6f99ab525f95edd2bb942afe68698"


class Field050ReleaseTests(unittest.TestCase):
    def test_package_readme_matches_pinned_identity(self):
        import tomllib

        root = Path(__file__).resolve().parents[1]
        project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
        readme = (root / project["readme"]).read_text(encoding="utf-8")
        self.assertIn(f"VV-Field-v{fetch_field.V050}.pt", readme)
        self.assertIn(f"defaults to v{fetch_field.CURRENT}", readme)
        self.assertIn(PIN, readme)

    def test_explicit_download_only(self):
        self.assertEqual(fetch_field.V050_WEIGHTS, PIN)
        self.assertEqual(fetch_field.CURRENT, "0.4.0")
        blob = b"offline sample"
        digest = hashlib.sha256(blob).hexdigest()
        with TemporaryDirectory() as tmp, patch.object(fetch_field, "V050_WEIGHTS", digest):
            path, out = Path(tmp) / "in.pt", Path(tmp) / "out.pt"
            path.write_bytes(blob)
            for version in (None, "0.4.0"):
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    fetch_field.fetch(out, archive=path, version=version)
            with self.assertRaisesRegex(ValueError, "variant"):
                fetch_field.fetch(out, archive=path, version="0.5.0", variant="wide")
            path.write_bytes(blob + b"!")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                fetch_field.fetch(out, archive=path, version="0.5.0")
            self.assertFalse(out.exists())
            path.write_bytes(blob)
            with redirect_stdout(StringIO()) as stdout:
                fetch_field.main(["--version", "0.5.0", "--archive", str(path), "--output", str(out)])
            report = json.loads(stdout.getvalue())
            self.assertEqual((report["version"], report["sha256"]), ("0.5.0", digest))
            self.assertEqual(out.read_bytes(), blob)

    @unittest.skipUnless(find_spec("torch") and find_spec("torchvision"), "Install field extra")
    def test_identity_follows_digest_only(self):
        import torch
        from volokitin_vision.detectors import field
        from volokitin_vision.detectors.field import v04, v05

        self.assertEqual(v04.V050_WEIGHTS, PIN)
        self.assertEqual(v05.VERSION, "0.5.0a1")
        record = dict(format="vv-field-0.4.0", version="0.4.0", categories=[(1, "person")], state={})
        sample = SimpleNamespace(valid=[], categories=[])
        for arg in ("checkpoint", "weights"):
            for digest, expected in ((PIN, "0.5.0"), (fetch_field.CURRENT_WEIGHTS, "0.4.0"), ("a"*64, "0.4.0")):
                with (
                    patch.object(field, "_read_checkpoint", return_value=(record, digest)),
                    patch.object(v04, "FieldNet", return_value=torch.nn.Identity()),
                    patch.object(v04, "load_state", side_effect=lambda net, state: net),
                ):
                    model = load_model("field", device="cpu", **{arg: "VV-Field-v0.5.0.pt"})
                self.assertEqual(model.adapter.version, expected)
                self.assertEqual(model.adapter.info["version"], expected)
                self.assertEqual(model.adapter.frame_stats()["version"], expected)
                self.assertEqual(model.adapter.architecture, "vv-field-0.4.0")
                result = evaluate(model, sample)
                self.assertEqual(result.get("model_version"), "0.5.0" if digest == PIN else None)
                self.assertEqual(result["weights_sha256"], digest)

    def test_explicit_download_does_not_fall_back_to_default(self):
        from io import BytesIO

        class Reply(BytesIO):
            status = 200

        with (
            TemporaryDirectory() as tmp,
            patch.dict("os.environ", {"HF_HUB_OFFLINE": "0"}),
            patch.object(fetch_field.urllib.request, "build_opener") as opener,
        ):
            target = Path(tmp) / "model.pt"
            opener.return_value.open.return_value = Reply(b"different checkpoint")
            with self.assertRaisesRegex(OSError, "SHA-256 mismatch"):
                fetch_field.fetch(target, version="0.5.0")
            self.assertFalse(target.exists())
            opener.return_value.open.assert_called_once_with(
                "https://github.com/yvolokitin/volokitin-vision/releases/download/"
                "vv-field-coco80-v0.5.0/VV-Field-v0.5.0.pt",
                timeout=60,
            )

    @unittest.skipUnless(find_spec("torch") and find_spec("torchvision"), "Install field extra")
    def test_cli_predict_version_and_exclusive_score(self):
        import torch
        from PIL import Image
        from volokitin_vision import cli
        from volokitin_vision.detectors import Prediction, field
        from volokitin_vision.detectors.field import v04

        record = dict(format="vv-field-0.4.0", version="0.4.0", categories=[(1, "person")], state={})
        with (
            TemporaryDirectory() as tmp,
            patch.object(field, "_read_checkpoint", return_value=(record, PIN)),
            patch.object(v04, "FieldNet", return_value=torch.nn.Identity()),
            patch.object(v04, "load_state", side_effect=lambda net, state: net),
        ):
            path = Path(tmp) / "frame.png"
            Image.new("RGB", (4, 4)).save(path)
            weights = Path(tmp) / "sample.pt"
            weights.touch()
            for flag, limit in (("--weights", 0.5618386268615723), ("--checkpoint", 0.8958013653755188)):
                args = ["volokitin-vision", "predict", "--adapter", "field", "--device", "cpu",
                        flag, str(weights), "--score", str(limit), str(path)]
                rows = [[Prediction(0, score, (1, 1, 3, 3)) for score in (limit, 0.99)]]
                with (
                    patch.object(v04.FieldDetector, "predict_batch", return_value=rows),
                    patch("sys.argv", args),
                    redirect_stdout(StringIO()) as stdout,
                ):
                    cli.main()
                data = json.loads(stdout.getvalue())
                self.assertEqual((data["version"], data["stats"]["version"]), ("0.5.0", "0.5.0"))
                self.assertEqual(data["weights_sha256"], PIN)
                self.assertEqual([d["score"] for d in data["detections"]], [0.99])
