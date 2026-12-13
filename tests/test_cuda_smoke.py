"""Portable GPU kit checks without a driver, framework, weights or external files."""
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from tools import cuda_smoke as smoke
from volokitin_vision.detectors import Detection


class SmokeTests(unittest.TestCase):
    def test_p95_uses_nearest_rank_and_requires_twenty_samples(self):
        self.assertIsNone(smoke.timing(range(1, 20))["p95_ms"])
        self.assertEqual(smoke.timing(range(20, 0, -1)), dict(n=20, p50_ms=10.5, p95_ms=19))

    def test_measured_predictions_exclude_warmup_and_compare_ordinary_nms(self):
        full = Detection(1, "person", 0.8, (10, 10, 100, 100), 0, (0, 0, 128, 128))
        part = Detection(1, "person", 0.9, (75, 10, 100, 100), 1, (75, 0, 203, 128))

        class Fake:
            adapter = SimpleNamespace(device="cpu", synchronize=lambda: None)
            calls = 0

            def predict(self, image, **options):
                self.calls += 1
                return SimpleNamespace(candidates=[full, part], detections=[full],
                                       stats=dict(timings_ms={}, batch_sizes=[2], windows=[full.window, part.window]))

        model, rows = Fake(), []
        result = smoke.measure(model, "synthetic", object(), [full.xyxy], "tiled", 2, 3, rows)
        self.assertEqual(model.calls, 5)
        self.assertEqual(len(rows), 3)
        self.assertEqual(result["min_tp"], 1)
        self.assertEqual(result["max_fp"], 0)
        self.assertIsNone(result["peak_allocated_bytes"])
        self.assertEqual(rows[1]["ordinary_nms"]["fp"], 1)
        self.assertEqual(rows[1]["measured"]["fp"], 0)

    def test_reload_checks_scores_pixels_classes_and_nonempty_predictions(self):
        det = dict(id=42, score=0.1, xyxy=[10, 20, 30, 40])
        a = dict(categories=[42], detections=[det])
        self.assertTrue(smoke.compare(a, a)["passed"])
        for bad in (dict(categories=[7]), dict(detections=[]), dict(detections=[dict(det, id=7)]),
                    dict(detections=[dict(det, score=0.101)]), dict(detections=[dict(det, xyxy=[9, 20, 30, 40])])):
            self.assertFalse(smoke.compare(a, a | bad)["passed"])
        empty = dict(a, detections=[])
        self.assertFalse(smoke.compare(empty, empty)["passed"])

    def test_driver_query_only_copies_numeric_driver_version(self):
        with patch.object(smoke.subprocess, "run") as query:
            query.return_value.stdout = "500.01\n500.01\n"
            self.assertEqual(smoke.driver_version(), "500.01")
            self.assertIn("--query-gpu=driver_version", query.call_args.args[0])
            query.return_value.stdout = "500.01 private-device-serial\n"
            self.assertIsNone(smoke.driver_version())
            query.side_effect = subprocess.TimeoutExpired("nvidia-smi", 10)
            self.assertIsNone(smoke.driver_version())

    def test_output_is_an_allowlist_with_checksums_and_never_replaces(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        (root / "model.pt").write_bytes(b"private model")
        (root / "run.log").write_text("private paths")
        report = {"stages": ["runtime"], "passed": False}
        archive = root / "results.zip"
        smoke.save_results(archive, report, [dict(measured={"tp": 1})])
        with ZipFile(archive) as z:
            self.assertEqual(set(z.namelist()), {"report.json", "predictions.jsonl", "run.log", "SHA256SUMS"})
            self.assertEqual(json.loads(z.read("report.json")), report)
            self.assertEqual(z.read("run.log"), b"runtime\n")
            for row in z.read("SHA256SUMS").decode().splitlines():
                digest, name = row.split()
                self.assertEqual(hashlib.sha256(z.read(name)).hexdigest(), digest)
        before = smoke.digest(archive)
        with self.assertRaises(FileExistsError):
            smoke.save_results(archive, report, [])
        self.assertEqual(smoke.digest(archive), before)
