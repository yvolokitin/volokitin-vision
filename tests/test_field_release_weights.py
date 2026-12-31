"""Opt-in checks with the published VV Field files. Never downloads anything.

Point VV_FIELD_V050 and, optionally, VV_FIELD_V040 at verified local copies:

    VV_FIELD_V050=VV-Field-v0.5.0.pt python -m unittest tests.test_field_release_weights

Every other Field test replaces the network or the digest with a stand-in.
These open the real files and run them on the image shipped with the checkout.
"""

import hashlib
import json
import os
import subprocess
import sys
import unittest
import warnings
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
IMAGE = ROOT / "assets" / "volokitin-vision-1280x640.jpg"
PARAMETERS = 5_903_772
# CPU output of both releases for IMAGE at the default score > 0.25, in score order.
# Scores are compared to 0.02 and corners to 2 px, to allow for other hardware.
RELEASES = {
    "0.5.0": dict(
        env="VV_FIELD_V050",
        sha256="86e751d89fc54ffe83d65a54ec24b325b9c6f99ab525f95edd2bb942afe68698",
        boxes=[
            ("train", 0.844, (566.6, 3.3, 1273.9, 624.7)),
            ("cell phone", 0.806, (710.8, 466.4, 779.3, 564.8)),
            ("car", 0.387, (564.6, 1.6, 1278.7, 628.5)),
            ("car", 0.315, (1090.4, 19.6, 1162.9, 108.8)),
        ],
    ),
    "0.4.0": dict(
        env="VV_FIELD_V040",
        sha256="04769bcb49dfffccb0081fcc6a8f95f6abd0e635fd5ff35c2c791886eb8b0ec8",
        boxes=[
            ("train", 0.828, (567.3, 3.5, 1273.0, 623.6)),
            ("cell phone", 0.778, (710.7, 466.6, 779.4, 564.9)),
            ("car", 0.438, (564.0, 3.0, 1277.7, 626.4)),
            ("car", 0.316, (1090.4, 19.8, 1163.0, 108.6)),
        ],
    ),
}


def _supplied():
    return {name: os.environ[spec["env"]] for name, spec in RELEASES.items() if os.environ.get(spec["env"])}


@unittest.skipUnless(find_spec("torch") and find_spec("torchvision"), "Install field extra")
@unittest.skipUnless(_supplied(), "Set VV_FIELD_V050 or VV_FIELD_V040 to a published checkpoint")
class PublishedWeights(unittest.TestCase):
    def test_identity_parameters_and_reference_boxes(self):
        from volokitin_vision import load_model

        for name, supplied in _supplied().items():
            spec = RELEASES[name]
            path = Path(supplied).resolve(strict=True)
            with self.subTest(release=name):
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), spec["sha256"])
                with warnings.catch_warnings():
                    warnings.simplefilter("error")
                    model = load_model("field", device="cpu", checkpoint=path)
                adapter = model.adapter
                self.assertEqual(adapter.version, name)
                self.assertIs(adapter.info["verified_release"], True)
                self.assertEqual(adapter.info["parameters"], PARAMETERS)
                self.assertEqual(len(model.categories), 80)
                result = model.predict(IMAGE)
                self.assertEqual(result.version, name)
                self.assertEqual([d.name for d in result.detections], [box[0] for box in spec["boxes"]])
                for found, (_, score, corners) in zip(result.detections, spec["boxes"], strict=True):
                    self.assertAlmostEqual(found.score, score, delta=0.02)
                    for value, expected in zip(found.xyxy, corners, strict=True):
                        self.assertAlmostEqual(value, expected, delta=2.0)

    def test_command_line_matches_python(self):
        from volokitin_vision import load_model

        import volokitin_vision

        package = str(Path(volokitin_vision.__file__).resolve().parents[1])
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [package, os.environ.get("PYTHONPATH")]))}
        for name, supplied in _supplied().items():
            path = Path(supplied).resolve(strict=True)
            with self.subTest(release=name), TemporaryDirectory() as work:
                expected = load_model("field", device="cpu", checkpoint=path).predict(IMAGE)
                target = Path(work) / "result.json"
                command = [sys.executable, "-m", "volokitin_vision", "predict", str(IMAGE), "--adapter", "field",
                           "--device", "cpu", "--checkpoint", str(path), "--json", str(target)]
                done = subprocess.run(command, capture_output=True, text=True, env=env, check=False)
                self.assertEqual(done.returncode, 0, done.stderr)
                saved = json.loads(target.read_text(encoding="utf-8"))
                self.assertEqual(saved["version"], name)
                self.assertEqual(saved["stats"]["weights_sha256"], RELEASES[name]["sha256"])
                self.assertEqual(len(saved["detections"]), len(expected.detections))
                for row, found in zip(saved["detections"], expected.detections, strict=True):
                    self.assertEqual(row["name"], found.name)
                    self.assertAlmostEqual(row["score"], found.score, places=5)
                    for value, other in zip(row["xyxy"], found.xyxy, strict=True):
                        self.assertAlmostEqual(value, other, places=2)


if __name__ == "__main__":
    unittest.main()
