"""COCO transfer controls, independent of the available training dataset."""

import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from benchmarks import field32_all


class TransferTests(unittest.TestCase):
    def test_long_recall_competes_with_short_boxes_and_preserves_score_order(self):
        from benchmarks.field32_long import matching

        # A short target takes the first detection. The second can match only
        # the long target. Filtering by length before matching inflates TP75.
        overlap = np.array([[0.90, 0.30], [0.85, 0.60]])
        self.assertEqual(matching(overlap, 0.75).tolist(), [0, -1])
        self.assertEqual(matching(overlap, 0.50).tolist(), [0, 1])
        ties = np.array([[0.75, 0.50], [0.75, 0.90]])
        self.assertEqual(matching(ties, 0.75).tolist(), [-1, 0])

    def test_long_recall_rejects_replaced_stream_and_wrong_order(self):
        from benchmarks.field32_long import COCO_SHA256, evaluate

        line = b'{"id": 71, "rows": []}\n'
        report = {
            "labels_sha256": COCO_SHA256,
            "category": "COCO-80",
            "frames": 5000,
            "maxDets": 100,
            "predictions_sha256": "0" * 64,
        }
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            evaluate("fixture", report, [line], ([71], {1}, {}))
        with self.assertRaisesRegex(ValueError, "Bad image ID"):
            evaluate("fixture", report, [line], ([72], {1}, {}))

    @unittest.skipUnless(
        find_spec("torch") and find_spec("pycocotools"), "COCO evaluator"
    )
    def test_category_ap_matches_known_sparse_labels_and_unsupported_class(self):
        from pycocotools.coco import COCO

        from benchmarks.field32_coco import score

        labels = COCO()
        labels.dataset = {
            "images": [{"id": 8, "width": 640, "height": 640}],
            "categories": [{"id": k, "name": f"class-{k}"} for k in (42, 7, 81)],
            "annotations": [
                {
                    "id": k,
                    "image_id": 8,
                    "category_id": k,
                    "bbox": [20, 45, 50, 40],
                    "area": 2000,
                    "iscrowd": 0,
                }
                for k in (7, 42)
            ],
        }
        data = [
            {"image_id": 8, "category_id": 42, "bbox": [20, 45, 50, 40], "score": 0.9}
        ]
        rows = []
        with redirect_stdout(io.StringIO()):
            labels.createIndex()
            measured = score(labels, data, category=None, breakdown=rows)
        self.assertAlmostEqual(measured["AP"], 50)
        self.assertEqual([r["category_id"] for r in rows], [7, 42, 81])
        self.assertEqual(rows[1]["name"], "class-42")
        self.assertAlmostEqual(rows[1]["ap"], 100)
        self.assertEqual(rows[0]["ap"], 0)
        self.assertIsNone(rows[2]["ap"])

    def test_clip_keeps_quarter_and_ignores_smaller_visible_fragments(self):
        boxes = np.array(
            [
                [0, -30, 20, 10, 40],
                [1, -31, 20, 10, 40],
                [2, 20, 20, 21, 33],
                [3, 70, 5, 93, 18],
                [4, 25, 30, 40, 50],
            ],
            np.float32,
        )
        kept, ignores = field32_all.visible_targets(
            boxes, np.array([[-10, 0, 9, 15]], np.float32), np.array([0, 10, 64, 64])
        )
        np.testing.assert_array_equal(kept, [[0, 0, 20, 10, 40], [4, 25, 30, 40, 50]])
        np.testing.assert_array_equal(
            ignores, [[0, 10, 9, 15], [0, 20, 10, 40], [20, 20, 21, 33]]
        )
        self.assertEqual(boxes[0, 1], -30)

    def test_no_annotations_and_whole_view_preserve_geometry(self):
        import random

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "image.png"
            Image.new("RGB", (192, 65)).save(path)
            frame = SimpleNamespace(path=path, boxes=[], ignored=[])
            for policy in ("visible", "whole"):
                _, (boxes, ignored, *_) = field32_all.augment(
                    frame, 128, random.Random(1), lambda *x: x, policy=policy
                )
                self.assertEqual(boxes.shape, (0, 5))
                self.assertEqual(ignored.shape, (0, 4))
            frame.boxes = [(80, (0, 0, 192, 65))]
            for seed in range(10):
                _, (boxes, ignored, _, _, valid) = field32_all.augment(
                    frame, 128, random.Random(seed), lambda *x: x, policy="whole"
                )
                self.assertEqual(ignored.shape, (0, 4))
                np.testing.assert_allclose(boxes[0, 1:], valid, atol=1e-5)
                self.assertEqual(boxes[0, 0], 79)

    def test_paired_works_on_both_streams_and_resume(self):
        def replay(start, workers):
            args = SimpleNamespace(
                steps=7, workers=workers, seed=7, side=128, coco_crops="paired"
            )
            group = [SimpleNamespace(name=i, boxes=[(1, None)]) for i in range(13)]
            with patch.object(
                field32_all,
                "augment",
                side_effect=lambda f, size, rng, fn, policy: (f.name, policy),
            ):
                return list(field32_all.batches(args, {"coco80": group}, None, start))

        batches = replay(0, 1)
        self.assertEqual(batches[3:], replay(3, 2))
        for batch in batches:
            for stream in (batch[:8], batch[8:]):
                self.assertEqual(sum(p == "whole" for _, p in stream), len(stream) // 2)

    def test_subset_binds_names_and_pixels_to_official_training_images(self):
        images = {k: f"{k:012d}.jpg" for k in (22, 43)}
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            subset = root / "index.json"
            selected = root / images[43]
            selected.write_bytes(b"training pixels")
            sha = hashlib.sha256(selected.read_bytes()).hexdigest()
            for records in (
                {},
                {"unseen.jpg": sha},
                dict.fromkeys(images.values(), sha),
            ):
                subset.write_text(json.dumps(records))
                with self.assertRaises(ValueError):
                    field32_all.subset_images(root, subset, images)
            subset.write_text(json.dumps({images[43]: sha}))
            self.assertEqual(
                field32_all.subset_images(root, subset, images), {43: images[43]}
            )
            selected.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                field32_all.subset_images(root, subset, images)

    def test_stream_is_repeatable_at_epoch_crossings_with_other_worker_count(self):
        frames = [SimpleNamespace(name=i, boxes=[(i % 3 + 1, None)]) for i in range(13)]

        def collect(start, workers):
            args = SimpleNamespace(steps=12, workers=workers, seed=7, side=96)
            with patch.object(
                field32_all,
                "augment",
                side_effect=lambda f, side, rng, fn: (f.name, rng.random()),
            ):
                return list(field32_all.batches(args, {"coco80": frames}, None, start))

        stream = collect(0, 1)
        self.assertEqual(stream[5:], collect(5, 3))
        self.assertTrue(all(len(item) == 10 for item in stream))
        basic = [index for row in stream for index, _ in row[:8]]
        for start in range(0, len(basic) - 12, 13):
            self.assertEqual(sorted(basic[start : start + 13]), list(range(13)))

    def test_augment_maps_ignore_and_real_boxes_identically_on_wide_images(self):
        import random

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "frame.png"
            Image.new("RGB", (77, 29)).save(path)
            rect = (0, 0, 77, 29)
            frame = SimpleNamespace(path=path, boxes=[(80, rect)], ignored=[rect])
            for i in range(24):
                pix, (boxes, ignored, side, classes, valid) = field32_all.augment(
                    frame, 128, random.Random(i), lambda *x: x
                )
                self.assertEqual((pix.shape, side, classes), ((128, 128, 3), 128, 80))
                self.assertEqual(boxes[0, 0], 79)
                np.testing.assert_allclose(boxes[:, 1:], ignored)
                np.testing.assert_allclose(ignored[0].clip(0, side), valid, atol=1e-5)
