"""Verify paired ordering, measured scope, timing statistics and input provenance."""

import json
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image


@unittest.skipUnless(find_spec("torch"), "Requires PyTorch")
class QuerySpeedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        from benchmarks import query_speed

        cls.t = torch
        cls.speed = query_speed
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        cls.t.set_num_threads(cls.threads)

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_exact_paired_schedule_and_warmup_exclusion(self):
        s = self.speed
        frame = Image.new("RGB", (4, 3))
        panel = [(k, frame, str(k)) for k in range(128)]
        model = SimpleNamespace(training=False, side=640)
        with (
            patch.object(s, "predict", return_value=[None] * 100) as predict,
            patch.object(s, "synchronize") as synchronize,
            patch.object(s.time, "perf_counter_ns", side_effect=range(1024)) as clock,
            patch.object(Image, "open", side_effect=AssertionError),
            patch.object(s.json, "dumps", side_effect=AssertionError),
        ):
            samples = s.measure(model, model, panel, "cpu")
        self.assertEqual(len(samples), 512)
        self.assertEqual(predict.call_count, 512 + 2 * s.WARMUP)
        self.assertEqual(synchronize.call_count, 1024 + 2 * s.WARMUP)
        self.assertEqual(clock.call_count, 1024)
        for repeat in range(2):
            xs = samples[256 * repeat : 256 * (repeat + 1)]
            roles = ["query", "control"] if repeat == 0 else ["control", "query"]
            self.assertEqual([x["model"] for x in xs], roles * 128)
            self.assertEqual([x["image_id"] for x in xs], [i // 2 for i in range(256)])
            self.assertEqual([x["position"] for x in xs], [0, 1] * 128)
            self.assertTrue(
                all(x["repeat"] == repeat and x["seconds"] == 1e-9 for x in xs)
            )

    def test_pixel_conversion_and_cpu_detections_match_for_either_interface(self):
        s, t = self.speed, self.t
        rgb = Image.new("RGB", (72, 48), (255, 0, 127))
        scores = t.zeros(1, 300, 80)
        scores[:, 0, 79] = 4
        boxes = t.full((1, 300, 4), 0.5)

        def detector(values):
            self.assertEqual(values.shape, (1, 3, 32, 32))
            self.assertEqual(values.dtype, t.float32)
            t.testing.assert_close(values[0, :, 0, 0], t.tensor([1, 0, 127 / 255]))
            return scores, boxes

        def donor(values):
            z, b = detector(values)
            return SimpleNamespace(
                intermediate_logits=t.stack([-z, z], 1),
                intermediate_reference_points=t.stack([b * 0.7, b], 1),
            )

        rows = s.predict(detector, "query", 42, rgb, 32, "cpu")
        self.assertEqual(rows, s.predict(donor, "control", 42, rgb, 32, "cpu"))
        self.assertEqual(len(rows), 100)
        self.assertEqual(rows[0]["image_id"], 42)
        self.assertEqual(rows[0]["category_id"], 90)
        self.assertEqual(rows[0]["bbox"], [18, 12, 36, 24])

    def test_decoding_ascending_ids_metadata_and_paired_summary(self):
        s = self.speed
        root = self.root
        (root / "annotations").mkdir()
        (root / "val2017").mkdir()
        labels = root / "annotations/instances_val2017.json"
        data = {
            "images": [
                {"id": i, "file_name": f"{i:012d}.jpg", "width": 9, "height": 7}
                for i in range(5000, 0, -1)
            ],
            "categories": [{"id": i} for i in s.source.IDS],
        }
        labels.write_text(json.dumps(data))
        for i in (1, 2):
            Image.new("L", (9, 7), color=i).save(root / f"val2017/{i:012d}.jpg")
        checkpoint = root / "query.pt"
        weight = root / "model.safetensors"
        config = root / "config.json"
        for path in (checkpoint, weight, config):
            path.write_bytes(path.name.encode())
        model = SimpleNamespace(training=False, side=640, kind="joint", parameters=list)
        target = root / "speed"
        times = [1, 14, 3, 10, 6, 5, 2, 7]
        clock = [value for delay in times for value in (0, delay * 1_000_000)]

        def check_rgb(model, role, key, rgb, side, device):
            self.assertEqual(rgb.mode, "RGB")
            self.assertEqual(rgb.getpixel((0, 0)), (key,) * 3)
            self.assertFalse(target.exists())
            return [None] * 100

        with (
            patch.dict(
                sys.modules, {"transformers": SimpleNamespace(__version__="test")}
            ),
            patch.object(s, "VAL_SHA", s.sha(labels)),
            patch.object(s, "PANEL", 2),
            patch.object(s.source, "WEIGHTS", s.sha(weight)),
            patch.object(s.source, "CONFIG", s.sha(config)),
            patch.object(s.bundle, "load", return_value=model),
            patch.object(s.source, "load_source", return_value=model),
            patch.object(s, "predict", side_effect=check_rgb),
            patch.object(s.time, "perf_counter_ns", side_effect=clock),
        ):
            result = s.run(root, root, checkpoint, target, "cpu")
        self.assertEqual(result["query"]["frames"], 4)
        self.assertAlmostEqual(result["query"]["fps"], 250)
        self.assertAlmostEqual(result["query"]["mean_ms"], 4)
        self.assertAlmostEqual(result["query"]["p50_ms"], 4)
        self.assertAlmostEqual(result["query"]["p95_ms"], 7)
        self.assertAlmostEqual(result["control"]["fps"], 125)
        self.assertAlmostEqual(result["control"]["p95_ms"], 14)
        self.assertEqual(result["samples_sha256"], s.sha(target / "samples.jsonl"))
        self.assertEqual(result["checkpoint_sha256"], s.sha(checkpoint))
        self.assertEqual(result["source_sha256"], s.sha(weight))
        summary = json.loads((target / "summary.json").read_bytes())
        self.assertEqual(summary["control"], result["control"])
        self.assertEqual(len((target / "samples.jsonl").read_text().splitlines()), 8)
        with self.assertRaises(FileExistsError):
            s.run(root, root, checkpoint, target, "cpu")
        with self.assertRaisesRegex(ValueError, "val2017 labels"):
            s.decode(root)

    def test_rejects_unsorted_images_and_missing_detections(self):
        s = self.speed
        model = SimpleNamespace(training=False, side=640)
        panel = [(1, None, "a"), (2, None, "b")]
        with patch.object(s, "PANEL", 2), patch.object(s, "predict", return_value=[]):
            with self.assertRaisesRegex(ValueError, "ordered"):
                s.measure(model, model, panel[::-1], "cpu")
            with self.assertRaisesRegex(ValueError, "100 ranked"):
                s.measure(model, model, panel, "cpu")
