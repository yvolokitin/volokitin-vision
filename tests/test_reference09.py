"""Verify the deployment reference with deterministic predictions and tiny RGB fixtures."""
from io import StringIO
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from benchmarks.reference09 import METHODS, SEED, _counts, _measure, _request, _summarize
from volokitin_vision.datasets.coco import Frame, pixel_digest
from volokitin_vision.detectors import Detection


def _person(side, score):
    return Detection(1, "person", score, (0, 0, side, side), 0, (0, 0, 64, 64))


class _Fake:
    def __init__(self):
        self.adapter = Mock()
        self.calls = []
        self.retries = []

    def predict(self, rgb, **options):
        self.calls.append((rgb.size, options))
        return SimpleNamespace(
            stats={"timings_ms": {"total": 20., "detector": 15.},
                   "retries": self.retries, "batch_sizes": [1], "windows": [(0, 0, 64, 64)]},
            detections=[_person(32, .9), _person(10, .8)],
        )


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        self.frames = []
        for i in range(2):
            image = Image.new("RGB", (64, 64), (i, i, 0))
            path = folder / f"{i}.png"
            image.save(path)
            self.frames.append(Frame(path, i, 64, 64,
                                     ((1, (0, 0, 32, 32)), (1, (0, 0, 10, 10))),
                                     (10, 11), (("group_id", "local"),), pixel_digest(image)))

    def test_quality_uses_only_first_repeat_and_ignores_warmups(self):
        model = _Fake()
        stream = StringIO()
        report = _measure(model, "fixture", self.frames, 2, 3, stream, None, random.Random(SEED))
        rows = [json.loads(line) for line in stream.getvalue().splitlines()]
        self.assertEqual(len(model.calls), len(METHODS) * (2 + 3 * 2))
        self.assertEqual(len(rows), len(METHODS) * 3 * 2)
        self.assertEqual(len({(r["repeat"], r["image_id"], r["method"]) for r in rows}), len(rows))
        self.assertTrue(all(("detections_xyxy_score" in r) == (r["repeat"] == 0) for r in rows))
        self.assertTrue(all(opt["score"] == .25 and opt["classes"] == ["person"] for _, opt in model.calls))
        for row in report["methods"].values():
            self.assertEqual(row["samples"], 6)
            self.assertEqual(row["fixed"], dict(tp=4, fp=0, fn=0, gt=4, small_tp=2, small_gt=2))
            self.assertIsNone(row["latency_ms"]["p95"])
            self.assertIsNone(row["gpu_peak_allocated_bytes"])

    def test_small_matching_and_duplicate_fp(self):
        counts = _counts(self.frames[0], [_person(10, .95), _person(10, .9)])
        self.assertEqual(counts, dict(tp=1, fp=1, fn=1, gt=2, small_tp=1, small_gt=1))

    def test_cuda_reset_synchronization_and_per_request_peak(self):
        model, cuda = _Fake(), Mock()
        cuda.max_memory_allocated.return_value = 123
        cuda.max_memory_reserved.return_value = 456
        with patch("benchmarks.reference09.perf_counter", side_effect=[2., 2.025, 2.026]):
            row, _ = _request(model, Image.new("RGB", (64, 64)), "grid-512", cuda)
        self.assertAlmostEqual(row["latency_ms"], 21.)
        self.assertAlmostEqual(row["decoded_call_ms"], 26.)
        self.assertEqual(row["gpu_peak_allocated_bytes"], 123)
        self.assertEqual(row["gpu_peak_reserved_bytes"], 456)
        cuda.reset_peak_memory_stats.assert_called_once_with()
        self.assertEqual(model.adapter.synchronize.call_count, 2)
        model.retries = [{"retry": 1}]
        with self.assertRaisesRegex(RuntimeError, "Memory retry"):
            _request(model, Image.new("RGB", (64, 64)), "grid-512", cuda)

    def test_p95_minimum_and_first_repeat_only(self):
        rows = [dict(repeat=i//4, counts=dict(tp=1), latency_ms=i+1,
                     gpu_peak_allocated_bytes=100+i) for i in range(20)]
        result = _summarize(rows, 4, 5)
        self.assertEqual(result["latency_ms"]["p95"], 19.)
        self.assertEqual(result["fixed"]["tp"], 4)
        self.assertEqual(result["gpu_peak_allocated_bytes"], 119)
        with self.assertRaisesRegex(ValueError, "Missing"):
            _summarize(rows[:-1], 4, 5)
