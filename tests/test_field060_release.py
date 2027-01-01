"""VV Field v0.6.0 identity, its own default cutoff and its download. No real weights."""
import hashlib
import json
import unittest
import warnings
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

from PIL import Image

from tools import fetch_field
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


class Field060DownloadTests(unittest.TestCase):
    def test_pins_and_package_version(self):
        import tomllib

        root = Path(__file__).resolve().parents[1]
        project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
        self.assertEqual(project["version"], "0.6.0")
        self.assertEqual((fetch_field.V060, fetch_field.V060_WEIGHTS), ("0.6.0", PIN))
        self.assertEqual(fetch_field.V060_ZIP, "1fd458aa6fe1ebaec51a69f9c70088e407b9e8966c4b072aced3f3b7d7b0e50c")
        self.assertEqual(fetch_field.CURRENT, "0.4.0")
        readme = (root / project["readme"]).read_text(encoding="utf-8")
        self.assertIn(PIN, readme)
        self.assertIn("volokitin_vision-0.6.0-py3-none-any.whl", readme)
        # The bundle holds this file, so it cannot state the digest of the bundle.
        self.assertNotIn(fetch_field.V060_ZIP, readme + (root / "README.md").read_text(encoding="utf-8"))
        sums = (root / "docs/releases/field-0.6.0/SHA256SUMS").read_text(encoding="ascii").split()
        listed = dict(zip(sums[1::2], sums[::2]))
        self.assertEqual(listed["VV-Field-v0.6.0.pt"], PIN)
        self.assertEqual(listed["VV-Field-v0.6.0.zip"], fetch_field.V060_ZIP)

    def test_release_file_and_bundle_need_the_explicit_version(self):
        blob = b"offline checkpoint"
        packed = BytesIO()
        with ZipFile(packed, "w") as bundle:
            bundle.writestr("VV-Field-v0.6.0.pt", blob)
            bundle.writestr("MODEL-CARD.md", "notes")
        pins = dict(V060_WEIGHTS=hashlib.sha256(blob).hexdigest(),
                    V060_ZIP=hashlib.sha256(packed.getvalue()).hexdigest())
        with TemporaryDirectory() as tmp, patch.multiple(fetch_field, **pins):
            out = Path(tmp) / "out.pt"
            for name, data in (("in.pt", blob), ("bundle.zip", packed.getvalue())):
                path = Path(tmp) / name
                path.write_bytes(data)
                # Another version, or none, names the release of the file and saves nothing.
                for version in (None, "0.4.0", "0.5.0"):
                    with (
                        self.subTest(name=name, version=version),
                        self.assertRaisesRegex(ValueError, r"VV Field 0\.6\.0\. Pass --version 0\.6\.0\.$"),
                    ):
                        fetch_field.fetch(out, archive=path, version=version)
                with self.assertRaisesRegex(ValueError, "variant"):
                    fetch_field.fetch(out, archive=path, version="0.6.0", variant="wide")
                self.assertFalse(out.exists())
                with redirect_stdout(StringIO()) as stdout:
                    fetch_field.main(["--version", "0.6.0", "--archive", str(path), "--output", str(out)])
                report = json.loads(stdout.getvalue())
                self.assertEqual((report["version"], report["sha256"]), ("0.6.0", pins["V060_WEIGHTS"]))
                self.assertEqual(out.read_bytes(), blob)
                out.unlink()
            path.write_bytes(blob + b"!")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch$"):
                fetch_field.fetch(out, archive=path, version="0.6.0")
            self.assertFalse(out.exists())

    def test_download_stays_with_the_requested_release(self):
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
                fetch_field.fetch(target, version="0.6.0")
            self.assertFalse(target.exists())
            opener.return_value.open.assert_called_once_with(
                "https://github.com/yvolokitin/volokitin-vision/releases/download/"
                "vv-field-coco80-v0.6.0/VV-Field-v0.6.0.pt",
                timeout=60,
            )

    def test_default_notice_names_the_new_model(self):
        reply = {"checkpoint": "x.pt", "version": "0.4.0", "variant": None, "sha256": "0" * 64}
        for argv, noted in ((["--output", "x.pt"], True), (["--output", "x.pt", "--version", "0.6.0"], False)):
            with (
                self.subTest(argv=argv),
                patch.object(fetch_field, "fetch", return_value=reply),
                redirect_stdout(StringIO()) as stdout,
                redirect_stderr(StringIO()) as stderr,
            ):
                fetch_field.main(argv)
            self.assertEqual(json.loads(stdout.getvalue()), reply)
            self.assertEqual("Pass --version 0.6.0 for the most accurate model" in stderr.getvalue(), noted)


if __name__ == "__main__":
    unittest.main()
