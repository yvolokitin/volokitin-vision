"""Inject a CPU-only detector to exercise collection and replay."""

from dataclasses import replace
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from benchmarks.collect import _digest, _summary, collect, replay, verify
from volokitin_vision.datasets import load_dataset
from volokitin_vision.detectors import Category, Prediction
from volokitin_vision.inference import predict


class Stub:
    categories = (Category(42, "kite", 8),)
    device, dtype, backend, version = "cpu", "float32", "stub", "1"
    runtime = "CPU stub"
    weights_sha256 = "a" * 64
    max_detections = 2

    def __init__(self):
        self.adapter = self
        self.requests = 0

    def synchronize(self):
        pass

    def predict(self, path, **kwargs):
        self.requests += 1
        return predict(self, path, **kwargs)

    def predict_batch(self, images, score, *, input_size):
        return [[Prediction(8, 0.11, (0, 0, 5, 6)), Prediction(8, 0.10, (0, 0, 5, 6))]
                for image in images]


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        for split, ids in (("train", [99]), ("valid", [23, 58])):
            folder = root / split
            folder.mkdir()
            for i in ids:
                Image.new("RGB", (10, 7), (i, 1, 2)).save(folder / f"{i}.png")
            data = {
                "categories": [{"id": 42, "name": "kite"}],
                "images": [{"id": i, "file_name": f"{i}.png", "width": 10, "height": 7} for i in ids],
                "annotations": [{"id": 1, "image_id": ids[0], "category_id": 42, "bbox": [0, 0, 5, 6]}],
            }
            (folder / "_annotations.coco.json").write_text(json.dumps(data))
        self.output = root / "benchmark"
        self.cfg = json.loads((Path(__file__).resolve().parents[1] / "configs/hires.json").read_text())
        self.ds = load_dataset(root)

    def test_overview_is_distinct_and_counted_in_product_benchmarks(self):
        cfg = json.loads((Path(__file__).resolve().parents[1] / "configs/context.json").read_text())
        cfg["methods"]["context-1024"].update(tile_size=7, overlap=1)
        with self.assertRaisesRegex(ValueError, "batch_merge"):
            collect(self.ds, dict(cfg, batch_merge="nms"), self.output, Stub)
        result = collect(self.ds, cfg, self.output, Stub)
        self.assertEqual(verify(self.output), result)
        self.assertEqual(json.loads((self.output/"manifest.json").read_text())["batch_merge"], "seam_nms")
        for line in (self.output/"frames.jsonl").read_text().splitlines():
            row = json.loads(line)
            if row["method"] == "context-1024":
                self.assertEqual(row["stats"]["overview_tile_id"], 2)
                self.assertEqual(row["stats"]["batch_sizes"], [2, 1])
                self.assertEqual(row["stats"]["windows"][-1], [0, 0, 10, 7])
                self.assertEqual(len(row["candidates"]), 6)

    def test_collection_warmups_replay_and_missing_id(self):
        model = Stub()
        result = collect(self.ds, self.cfg, self.output, lambda: model)
        self.assertEqual(model.requests, 3 * (10 + 5 * 2))
        self.assertEqual(result["whole-960"]["samples"], 10)
        self.assertEqual(verify(self.output), result)
        manifest = json.loads((self.output / "manifest.json").read_text())
        self.assertEqual(manifest["runtime"], "CPU stub")
        self.assertIn("machine", manifest["hardware"])
        records = self.output / "frames.jsonl"
        lines = records.read_text().splitlines(keepends=True)
        first = json.loads(lines[0])
        self.assertEqual(first["weights_sha256"], Stub.weights_sha256)
        self.assertEqual(len(first["candidates"]), 2)
        self.assertEqual(len(first["detections"]), 1)
        self.assertEqual(first["stats"]["batch_sizes"], [1])
        self.assertEqual(first["stats"]["windows"], [[0, 0, 10, 7]])
        self.assertEqual(replay(self.output, 0.10)["whole-512"]["classes"]["kite"]["tp"], 1)
        self.assertEqual(replay(self.output, 0.25)["whole-512"]["classes"]["kite"]["fn"], 1)
        with self.assertRaisesRegex(ValueError, "recorded floor"):
            replay(self.output, 0)
        first["candidates"].pop()
        records.write_text(json.dumps(first) + "\n" + "".join(lines[1:]))
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            replay(self.output, 0.1)
        records.write_text("".join(lines[1:]))
        with self.assertRaisesRegex(ValueError, "Missing"):
            verify(self.output)
        records.write_text("".join([lines[1], *lines[1:]]))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            verify(self.output)

    def test_invalid_floor_iou_batches_and_retry_accounting(self):
        expected = collect(self.ds, self.cfg, self.output, Stub)
        records = self.output / "frames.jsonl"
        lines = records.read_text().splitlines(keepends=True)
        first = json.loads(lines[0])

        def update(**changes):
            row = {**first, "stats": {**first["stats"], **changes}}
            records.write_text(json.dumps(row) + "\n" + "".join(lines[1:]))

        for changes in ({"score": 0.1}, {"iou": 0.4}, {"batch_sizes": [0, 1]},
                        {"batch_sizes": [2, -1]}, {"batch_sizes": [True]}, {"batch_sizes": [2]},
                        {"calls": 0}, {"calls": 1, "retries": [{"stage": "detector"}]}):
            update(**changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                verify(self.output)
        update(retries=[{"stage": "crop"}, {"stage": "detector"}, {}], calls=3)
        manifest = self.output / "manifest.json"
        meta = json.loads(manifest.read_text())
        # A synthetically re-instrumented request needs fresh checksums.
        meta["frames_sha256"] = hashlib.sha256(records.read_bytes()).hexdigest()
        del meta["manifest_sha256"]
        meta["manifest_sha256"] = _digest(meta)
        manifest.write_text(json.dumps(meta))
        self.assertEqual(verify(self.output), expected)
        manifest.write_text(json.dumps({**meta, "score_exclusive": 0.0}))
        with self.assertRaisesRegex(ValueError, "Manifest score floor"):
            replay(self.output, 0.0)

    def test_legacy_replay_rejects_downgraded_schema_two_rows(self):
        collect(self.ds, self.cfg, self.output, Stub)
        manifest = self.output / "manifest.json"
        meta = json.loads(manifest.read_text())
        meta["schema"] = 1
        for key in ("manifest_sha256", "frames_sha256", "protocol_sha256"):
            del meta[key]
        manifest.write_text(json.dumps(meta))
        with self.assertRaisesRegex(ValueError, "manifest schema"):
            verify(self.output)
        for key in ("max_detections_per_frame", "method_order", "batch_merge", "warmup_per_method_per_size"):
            del meta[key]
        manifest.write_text(json.dumps(meta))
        records = self.output / "frames.jsonl"
        rows = [json.loads(line) for line in records.read_text().splitlines()]
        for row in rows:
            del row["protocol_sha256"]
            del row["stats"]["before_frame_cap"]
        for location, key in ((rows[-1], "protocol_sha256"), (rows[-1]["stats"], "before_frame_cap")):
            location[key] = None
            records.write_text("".join(json.dumps(row) + "\n" for row in rows))
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "Schema 2 record"):
                replay(self.output, 0.1)
            del location[key]
        records.write_text("".join(json.dumps(row) + "\n" for row in rows))
        with self.assertWarnsRegex(UserWarning, "Legacy schema 1"):
            self.assertEqual(verify(self.output)["whole-512"]["integrity"], "legacy-unhashed")

    def test_rejects_mismatched_classes_and_high_floor(self):
        fake = Stub()
        fake.categories = (Category(5, "kite", 8),)
        with self.assertRaisesRegex(ValueError, "category IDs"):
            collect(self.ds, self.cfg, self.output, lambda: fake)
        with self.assertRaisesRegex(ValueError, "floor"):
            collect(self.ds, {**self.cfg, "score": 0.25}, self.output, Stub)
        self.assertFalse(self.output.exists())

    def test_per_resolution_warmup_and_minimum_for_p95(self):
        stub = Stub()
        one, two = self.ds.valid
        Image.new("RGB", (20, 7)).save(two.path)
        mixed = replace(self.ds, valid=(one, replace(two, width=20)))
        result = collect(mixed, self.cfg, self.output, lambda: stub)
        self.assertEqual(stub.requests, 3 * 2 * (10 + 5))
        groups = result["whole-512"]["by_resolution"]
        self.assertEqual(set(groups), {"10x7", "20x7"})
        for item in groups.values():
            self.assertEqual(item["samples"], 5)
            self.assertIsNone(item["timings_ms"]["total"]["p95"])
            self.assertFalse(item["p95_eligible"])
        self.assertIsNone(_summary(range(19))["p95"])
        self.assertEqual(_summary(range(20))["p95"], 18)

    def test_require_groups_and_cleanup_failed_run(self):
        with self.assertRaisesRegex(ValueError, "group_id"):
            collect(self.ds, self.cfg, self.output, Stub, require_groups=True)
        with self.assertRaisesRegex(ValueError, "Batch detectors"):
            collect(self.ds, dict(self.cfg, methods={"frame": {"mode": "native"}}), self.output, Stub)
        self.assertFalse(self.output.exists())

    def test_native_cap_sorted_across_entire_frame(self):
        class Dense(Stub):
            def predict_frame(self, image, score):
                return [Prediction(8, i / 600., (0, 0, 1, 1)) for i in range(1, 601)]

        cfg = dict(self.cfg, methods={"frame": {"mode": "native"}}, repeats=1, score=0.)
        collect(self.ds, cfg, self.output, Dense)
        row = json.loads((self.output / "frames.jsonl").read_text().splitlines()[0])
        self.assertEqual(len(row["candidates"]), 600)
        self.assertEqual(len(row["detections"]), 500)
        self.assertEqual(row["detections"][-1]["score"], 101 / 600.)
