"""Split, provenance and COCO denominator checks for train-only Field screens."""

import hashlib
import json
import random
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from benchmarks import field_dev as dev
from tools.night09 import encode, sha


def digest(ids):
    return hashlib.sha256(encode(ids)).hexdigest()


class Protocol(unittest.TestCase):
    @unittest.skipUnless(
        find_spec("torch") and find_spec("torchvision"), "Requires field extra"
    )
    def test_skip_both_prior_runs_before_sampling_probe(self):
        order = list(range(10000, 30000))
        post = set(random.Random(5101).sample(order, 8192))
        shuffled = order.copy()
        random.Random(5119 * 10_000_000).shuffle(shuffled)
        kd = set(shuffled[:8000])
        available = sorted(set(order[:2500]) - post - kd)
        probe = sorted(random.Random(5144).sample(available, 512))
        reserve = sorted(set(available) - set(probe))
        expected = {"dev": probe, "reserve": reserve}
        checksums = {s: digest(v) for s, v in expected.items()}
        images = [{"id": i} for i in reversed(order)]
        with (
            patch.object(dev.protocol, "holdout_ids", return_value=order[:2500]),
            patch.dict(dev.SPLITS, checksums),
        ):
            self.assertEqual(dev.partition({"images": images}), expected)
            dev.SPLITS["reserve"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "reserve"):
                dev.partition({"images": images})

    def test_reject_unknown_split_and_unpinned_selection(self):
        with self.assertRaisesRegex(ValueError, "dev or reserve"):
            dev.prepare(".", "val2017")
        for split in dev.SPLITS:
            with self.assertRaisesRegex(ValueError, "image IDs"):
                dev._check_ids(split, [1, 2, 3])

    def test_bad_rows_and_output_cap(self):
        image = Image.new("RGB", (10, 10))
        hit = (0, 0, 10, 10, 79, 0.9)
        rows = dev._rows(54, image, [hit] * 101)
        self.assertEqual(len(rows), 100)
        self.assertEqual(rows[0]["category_id"], 90)
        for bad in (
            (0, 0, 11, 10, 79, 0.8),
            (0, 0, 10, 10, 80, 0.8),
            (0, 0, 10, 10, 0.5, 0.8),
            (0, 0, 10, 10, 0, 0.91),
            (0, 0, 10, 10, 0, float("nan")),
        ):
            with self.assertRaisesRegex(ValueError, "Invalid"):
                dev._rows(54, image, [hit, bad])


@unittest.skipUnless(find_spec("pycocotools"), "Requires COCO evaluator")
class Scoring(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.train = self.root / "train2017"
        self.train.mkdir()
        labels = self.root / "annotations/instances_train2017.json"
        labels.parent.mkdir()
        images = []
        for key in (1, 2, 3):
            name = f"{key:012d}.jpg"
            Image.new("RGB", (32, 24), "white").save(self.train / name)
            images.append({"id": key, "width": 32, "height": 24, "file_name": name})
        boxes = [
            {
                "image_id": 1,
                "id": i,
                "category_id": cid,
                "bbox": [1, 2, 10, 10],
                "area": 100,
                "iscrowd": int(cid == 2),
                "segmentation": [],
            }
            for i, cid in enumerate([1, 2, 90], 1)
        ]
        # A regular bicycle would make that class scorable if frame 3 leaked.
        boxes.append({**boxes[1], "image_id": 3, "id": 4, "iscrowd": 0})
        data = {
            "images": images,
            "categories": [{"id": i, "name": n} for i, n in dev.VOCAB],
            "annotations": boxes,
        }
        labels.write_text(json.dumps(data))
        self.enterContext(patch.object(dev.protocol, "TRAIN_SHA256", sha(labels)))
        self.enterContext(patch.dict(dev.SPLITS, {"dev": digest([1, 2])}))
        self.enterContext(patch.object(dev, "partition", return_value={"dev": [1, 2]}))
        self.ds = dev.prepare(self.root)
        self.out = self.root / "results"
        self.path = self.root / "model.pt"
        self.path.write_bytes(b"fixture")

    def test_empty_predictions_score_zero_on_present_classes(self):
        info = dev.describe(self.ds)
        self.assertEqual(info["evaluated_classes"], 2)
        self.assertIn("bicycle", info["missing_categories"])
        self.assertNotIn(3, self.ds.gt.imgs)
        self.assertNotIn(4, self.ds.gt.anns)
        self.assertNotIn("segmentation", self.ds.gt.anns[1])
        metrics, cats = dev._score(self.ds.gt, [])
        self.assertEqual(metrics["AP"], 0)
        self.assertEqual(cats[0]["ap"], 0)
        self.assertIsNone(cats[1]["ap"])
        self.assertIsNone(metrics["AP_L"])

    def test_report_and_empty_frame_preserved(self):
        outputs = iter([[(1, 2, 11, 12, 0, 0.9)], []])
        info = {"checkpoint_sha256": sha(self.path)}
        with patch.object(dev, "_load", return_value=(lambda im: next(outputs), info)):
            report = dev.evaluate(self.ds, self.train, self.path, self.out)
        self.assertAlmostEqual(report["metrics"]["AP"], 50.0)
        self.assertEqual(report["evaluated_classes"], 2)
        self.assertEqual(len(report["by_category"]), 80)
        stream = self.out / "predictions.jsonl"
        self.assertEqual(sha(stream), report["predictions_sha256"])
        self.assertEqual(json.loads(stream.read_text().splitlines()[1])["rows"], [])
        self.assertEqual(json.loads((self.out / "report.json").read_text()), report)

    def test_modified_labels_and_weights(self):
        (self.root / "annotations/instances_train2017.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "original COCO"):
            dev.prepare(self.root)

        def mutate(image):
            self.path.write_bytes(b"other")
            return []

        info = {"checkpoint_sha256": sha(self.path)}
        with (
            patch.object(dev, "_load", return_value=(mutate, info)),
            self.assertRaisesRegex(ValueError, "changed"),
        ):
            dev.evaluate(self.ds, self.train, self.path, self.out)
        self.assertFalse((self.out / "report.json").exists())

    def test_no_device_fallback_wrong_hash_or_vocabulary(self):
        with self.assertRaisesRegex(ValueError, "explicit"):
            dev._load(self.path, "auto", None)
        with patch.object(dev, "resolve_device"):
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                dev._load(self.path, "cpu", "a" * 64)
            adapter = SimpleNamespace(
                weights_sha256=sha(self.path),
                device="cpu",
                net=SimpleNamespace(parameters=list, training=False),
                categories=dev.COCO[:1],
            )
            with patch.object(
                dev, "load_model", return_value=SimpleNamespace(adapter=adapter)
            ):
                for device in ("cpu", "mps"):
                    with self.assertRaisesRegex(ValueError, "device or COCO"):
                        dev._load(self.path, device, None)

    @unittest.skipUnless(
        find_spec("torch") and find_spec("torchvision"), "Requires field extra"
    )
    def test_candidate_archive_and_raw_weights_use_same_class_indices(self):
        adapter = SimpleNamespace(
            weights_sha256=sha(self.path),
            device="cpu",
            net=SimpleNamespace(parameters=list, training=False),
            categories=dev.COCO,
            recipe={"views": [[1.0, 0]]},
            predict_frame=lambda im, score: [
                SimpleNamespace(xyxy=(1, 2, 11, 12), head_index=79, score=0.9)
            ],
        )
        model = SimpleNamespace(
            parent=adapter,
            meta={"mode": "letterbox100"},
            params=5000,
            predict_frame=lambda im: [(1, 2, 11, 12, 79, 0.9)],
        )
        archive = self.path.with_suffix(".zip")
        archive.write_bytes(b"candidate")
        with (
            patch.object(
                dev, "load_model", return_value=SimpleNamespace(adapter=adapter)
            ),
            patch("benchmarks.field_candidate.load", return_value=model),
        ):
            raw = dev.evaluate(self.ds, self.train, self.path, self.out)
            zipped = dev.evaluate(self.ds, self.train, archive, self.root / "zipped")
        self.assertEqual(raw["predictions_sha256"], zipped["predictions_sha256"])
        self.assertEqual(raw["metrics"], zipped["metrics"])
        self.assertEqual(zipped["by_category"][-1]["category_id"], 90)
        self.assertAlmostEqual(zipped["by_category"][-1]["ap"], 100)
