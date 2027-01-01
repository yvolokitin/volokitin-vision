"""Model release identification and explicit v0.5.0 download. No real weights."""
import hashlib
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import warnings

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
                # A genuine file of another release names the flag to use.
                with self.assertRaisesRegex(ValueError, r"SHA-256 mismatch.*VV Field 0\.5\.0.*--version 0\.5\.0"):
                    fetch_field.fetch(out, archive=path, version=version)
            with self.assertRaisesRegex(ValueError, "variant"):
                fetch_field.fetch(out, archive=path, version="0.5.0", variant="wide")
            path.write_bytes(blob + b"!")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch$"):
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
        self.assertEqual(v04.V040_WEIGHTS, fetch_field.CURRENT_WEIGHTS)
        self.assertEqual(
            v04.RELEASES,
            {PIN: "0.5.0", fetch_field.CURRENT_WEIGHTS: "0.4.0", v04.V060_WEIGHTS: "0.6.0"},
        )
        # The E60 label must not read as a pre-release of the public v0.5.0.
        self.assertEqual(v05.VERSION, "e60-research-1")
        record = dict(format="vv-field-0.4.0", version="0.4.0", categories=[(1, "person")], state={})
        sample = SimpleNamespace(valid=[], categories=[])
        for arg in ("checkpoint", "weights"):
            # Any other file in the v0.4.0 format is custom, never a release.
            for digest, expected in ((PIN, "0.5.0"), (fetch_field.CURRENT_WEIGHTS, "0.4.0"), ("a"*64, "custom")):
                with (
                    patch.object(field, "_read_checkpoint", return_value=(record, digest)),
                    patch.object(v04, "FieldNet", return_value=torch.nn.Identity()),
                    patch.object(v04, "load_state", side_effect=lambda net, state: net),
                    warnings.catch_warnings(record=True) as caught,
                ):
                    warnings.simplefilter("always")
                    model = load_model("field", device="cpu", **{arg: "VV-Field-v0.5.0.pt"})
                # The name claims v0.5.0. Other bytes under that name must be reported.
                ours = [w for w in caught if issubclass(w.category, UserWarning)]
                self.assertEqual(len(ours), 0 if digest == PIN else 1)
                self.assertEqual(model.adapter.version, expected)
                self.assertEqual(model.adapter.info["version"], expected)
                self.assertEqual(model.adapter.frame_stats()["version"], expected)
                self.assertEqual(model.adapter.architecture, "vv-field-0.4.0")
                self.assertIs(model.adapter.info["verified_release"], expected != "custom")
                result = evaluate(model, sample)
                self.assertEqual(result.get("model_version"), None if expected == "custom" else expected)
                self.assertEqual(result["weights_sha256"], digest)

    def test_release_bundle_and_default_notice(self):
        from io import BytesIO
        from zipfile import ZipFile

        self.assertEqual(
            fetch_field.V050_ZIP, "8ce358ea4f4338f94f21bc05cf60354e8bea620290d837c68e2f4795b1ba9116"
        )
        blob = b"offline checkpoint"
        packed = BytesIO()
        with ZipFile(packed, "w") as bundle:
            bundle.writestr("VV-Field-v0.5.0.pt", blob)
            bundle.writestr("MODEL-CARD.md", "notes")
        pins = dict(V050_WEIGHTS=hashlib.sha256(blob).hexdigest(),
                    V050_ZIP=hashlib.sha256(packed.getvalue()).hexdigest())
        with TemporaryDirectory() as tmp, patch.multiple(fetch_field, **pins):
            path, out = Path(tmp) / "bundle.zip", Path(tmp) / "out.pt"
            path.write_bytes(packed.getvalue())
            with self.assertRaisesRegex(ValueError, r"VV Field 0\.5\.0.*--version 0\.5\.0\.$"):
                fetch_field.fetch(out, archive=path)
            # With --variant the version alone would be refused next.
            with self.assertRaisesRegex(ValueError, r"--version 0\.5\.0 without --variant\.$"):
                fetch_field.fetch(out, archive=path, variant="wide")
            report = fetch_field.fetch(out, archive=path, version="0.5.0")
            self.assertEqual((report["version"], report["sha256"]), ("0.5.0", pins["V050_WEIGHTS"]))
            self.assertEqual(out.read_bytes(), blob)
            # Only an implicit default download prints the notice. JSON stays on stdout.
            reply = {"checkpoint": "x.pt", "version": "0.4.0", "variant": None, "sha256": "0" * 64}
            for argv, noted in (
                (["--output", "x.pt"], True),
                (["--output", "x.pt", "--version", "0.4.0"], False),
                (["--output", "x.pt", "--archive", str(path)], False),
            ):
                with (
                    self.subTest(argv=argv),
                    patch.object(fetch_field, "fetch", return_value=reply),
                    redirect_stdout(StringIO()) as stdout,
                    redirect_stderr(StringIO()) as stderr,
                ):
                    fetch_field.main(argv)
                self.assertEqual(json.loads(stdout.getvalue()), reply)
                self.assertEqual("Fetching VV Field v0.4.0, the default" in stderr.getvalue(), noted)

    def test_missing_dependencies_name_the_extra_and_the_field_adapter(self):
        from volokitin_vision import cli, registry

        def missing(**options):
            raise ModuleNotFoundError("No module named 'torch'", name="torch")

        for adapter, options, expected in (
            ("field", dict(checkpoint="model.pt"), ["'field' adapter", "'field' dependencies"]),
            ("rfdetr", dict(checkpoint="model.pt"), ["'rfdetr' dependencies", 'load_model("field", ...)']),
            ("rfdetr", {}, ["'rfdetr' dependencies"]),
        ):
            with (
                self.subTest(adapter=adapter, options=options),
                patch.dict(registry._FACTORIES, {adapter: missing}),
                self.assertRaises(ModuleNotFoundError) as caught,
            ):
                load_model(adapter, **options)
            self.assertEqual(str(caught.exception), "No module named 'torch'")
            note = " ".join(caught.exception.__notes__)
            for text in expected:
                self.assertIn(text, note)
            self.assertEqual('load_model("field", ...)' in note, bool(options) and adapter == "rfdetr")

        with TemporaryDirectory() as tmp:
            image, weights = Path(tmp) / "photo.png", Path(tmp) / "model.pt"
            image.touch()
            weights.touch()
            for flags, hinted in (
                (["--checkpoint", str(weights)], True),
                (["--weights", str(weights)], True),
                ([], False),
                (["--adapter", "field", "--checkpoint", str(weights)], False),
            ):
                with (
                    self.subTest(flags=flags),
                    patch.object(cli, "load_model", side_effect=ImportError("No module named 'rfdetr'")),
                    patch("sys.argv", ["volokitin-vision", "predict", str(image), *flags]),
                    redirect_stdout(StringIO()),
                    redirect_stderr(StringIO()) as stderr,
                    self.assertRaises(SystemExit) as stop,
                ):
                    cli.main()
                self.assertEqual(stop.exception.code, 1)
                message = stderr.getvalue()
                extra = "field" if "--adapter" in flags else "rfdetr"
                self.assertIn(f'python -m pip install "WHEEL_FILE[{extra}]"', message)
                self.assertIn(f"python -m pip install -e '.[{extra}]'", message)
                self.assertEqual("add --adapter field" in message, hinted)

        # With rfdetr installed the default adapter reads the file and must name the right adapter.
        from volokitin_vision.detectors.rfdetr import validate_checkpoint

        for name in ("vv-field-0.4.0", "VV-Field-E60/research-1"):
            with self.subTest(format=name), self.assertRaisesRegex(ValueError, "--adapter field"):
                validate_checkpoint({"format": name, "state": {}})
        with self.assertRaisesRegex(ValueError, "Incompatible VV-HiRes"):
            validate_checkpoint({"format": "other"})

    @unittest.skipUnless(find_spec("torch") and find_spec("torchvision"), "Install field extra")
    def test_coco_precision_serializes_state_changes(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Event

        from volokitin_vision.detectors.field.v04 import coco

        starting, entered = Event(), Event()

        def other():
            starting.set()
            with coco.full_precision():
                entered.set()
                self.assertTrue(coco.tf32_disabled())

        # Release the outer context before asking the pool to join.
        with ThreadPoolExecutor(max_workers=1) as pool:
            with coco.full_precision():
                with coco.full_precision():
                    self.assertTrue(coco.tf32_disabled())
                pending = pool.submit(other)
                self.assertTrue(starting.wait(5))
                self.assertFalse(entered.wait(0.2))
            pending.result(timeout=5)
        self.assertTrue(entered.is_set())

    @unittest.skipUnless(find_spec("torch") and find_spec("torchvision"), "Install field extra")
    def test_coco_evaluation_pins_full_precision(self):
        import os
        import subprocess
        import sys

        import torch
        import volokitin_vision
        from volokitin_vision.detectors.field.v04 import coco

        from importlib.metadata import version

        switches, off = coco._tf32_switches()
        current = hasattr(torch.backends.cuda.matmul, "fp32_precision")  # PyTorch 2.9 and later
        self.assertEqual(off, "ieee" if current else False)
        cudnn, matmul = torch.backends.cudnn, torch.backends.cuda.matmul
        # Convolutions and matrix products each have a setting of their own.
        if current:
            named = [(cudnn.conv, "fp32_precision"), (cudnn.rnn, "fp32_precision"), (matmul, "fp32_precision")]
        else:
            named = [(cudnn, "allow_tf32"), (matmul, "allow_tf32")]
        self.assertCountEqual([(id(owner), name) for owner, name in switches],
                              [(id(owner), name) for owner, name in named])

        def state():
            return [getattr(owner, name) for owner, name in switches], torch.get_float32_matmul_precision()

        # In this process only what undoes exactly: the block itself, with mixed precision around it.
        before = state()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            with self.assertRaises(KeyError), coco.full_precision():
                self.assertTrue(coco.tf32_disabled())
                self.assertFalse(coco.autocast_active("cpu"))
                self.assertEqual(torch.nn.Conv2d(3, 4, 3)(torch.zeros(1, 3, 8, 8)).dtype, torch.float32)
                self.assertEqual(torch.get_float32_matmul_precision(), "highest")
                raise KeyError("stop")
            self.assertTrue(coco.autocast_active("cpu"))
        self.assertEqual(state(), before)

        # PyTorch cannot put back a cuDNN level once it is written, so the many
        # starting states run in a process of their own.
        script = Path(__file__).with_name("precision_states.py")
        package = str(Path(volokitin_vision.__file__).resolve().parents[1])
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [package, os.environ.get("PYTHONPATH")]))}
        done = subprocess.run([sys.executable, "-B", str(script)], capture_output=True, text=True, env=env, check=False)
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        self.assertIn(" ok", done.stdout)

        info = coco.environment("cpu")
        self.assertEqual(info["packages"]["torch"], version("torch"))
        self.assertLessEqual({"python", "platform", "machine", "threads"}, set(info))
        self.assertNotIn("gpu", info)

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
