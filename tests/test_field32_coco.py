"""COCO transfer controls, independent of the available training dataset."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from benchmarks import field32_all


class TransferTests(unittest.TestCase):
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
