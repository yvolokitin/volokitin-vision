"""Sparse component association, crop support and frozen track selection."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from benchmarks import sources12 as src


class SourceTests(unittest.TestCase):
    def setUp(self):
        self.frame = dict(id=11, width=400, height=400, group_id="place", sequence_id="s",
                          file_name="image.png", sha256="test")
        self.human = np.zeros((400, 400), dtype=bool)
        # Two diagonally touching blocks each below the minimum area.
        self.human[192:196, 198:200] = True
        self.human[196:200, 200:202] = True
        self.ann = dict(id=1, image_id=11, bbox=[196., 192., 8., 16.], mask_pixels=16,
                        attributes=dict(Foreground=True, occluded=False, track_id=4))

    def pairs(self, *annotations):
        return list(src._pairs(self.frame, annotations or [self.ann], self.human))

    def test_components_use_eight_neighbors_and_include_pixel_extent(self):
        row, = self.pairs()
        self.assertEqual([row[k] for k in ("mx", "my", "mw", "mh")], [198, 192, 4, 8])
        self.assertEqual([row[k] for k in ("x", "y", "w", "h")], self.ann["bbox"])
        self.human[192, 198] = False
        self.assertFalse(self.pairs(dict(self.ann, mask_pixels=15)))

    def test_small_occluded_label_still_vetoes_shared_component(self):
        other = dict(self.ann, id=2, bbox=[198.1, 192.25, .6, .25], mask_pixels=1,
                     attributes=dict(self.ann["attributes"], occluded=True))
        self.assertFalse(self.pairs(self.ann, other))

    def test_require_visible_foreground_and_nonempty_mask(self):
        for change in (dict(occluded=True), dict(Foreground=False)):
            self.assertFalse(self.pairs(dict(self.ann, attributes={**self.ann["attributes"], **change})))
        self.human[:] = False
        self.assertFalse(self.pairs(dict(self.ann, mask_pixels=0)))

    def test_unrelated_fragments_and_multiple_components(self):
        self.human[204, 198] = True
        self.assertEqual(len(self.pairs(dict(self.ann, mask_pixels=17))), 1)
        self.human[204:208, 198:202] = True
        self.assertFalse(self.pairs(dict(self.ann, mask_pixels=32)))
        with self.assertRaisesRegex(ValueError, "pixel count"):
            self.pairs()

    def test_centroid_must_be_inside_and_silhouette_clear_of_border(self):
        self.human[194:196, 182:198] = True
        self.assertFalse(self.pairs(dict(self.ann, mask_pixels=20)))
        self.human[:] = False
        self.human[1:192, 198] = True
        self.human[192:208, 100:300] = True
        self.assertEqual(len(self.pairs(dict(self.ann, mask_pixels=128))), 1)
        self.human[0, 198] = True
        self.assertFalse(self.pairs(dict(self.ann, mask_pixels=128)))

    def test_crop_support_includes_thresholds_on_every_side(self):
        row, = self.pairs()
        for axis in ("x", "y"):
            margin = row["w" if axis == "x" else "h"]/2
            for center, expected in ((192, True), (208, True), (191.99, False), (208.01, False)):
                self.assertEqual(src._eligible({**row, axis: center-margin}, 400, 400), expected)
        self.assertFalse(src._eligible(dict(row, h=15.99), 400, 400))

    def test_track_identity_largest_then_lowest_annotation_numeric_order(self):
        row, = self.pairs()
        data = [row, dict(row, annotation=4, h=17), dict(row, annotation=3, h=17),
                dict(row, annotation=2, sequence="t"), dict(row, annotation=5, track=11)]
        for rows in (data, reversed(data)):
            self.assertEqual([r["annotation"] for r in src._tracks(rows)], [3, 5, 2])

    def test_verify_entire_split_before_yielding(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            valid = root/"valid"
            valid.mkdir()
            source, mask = valid/"image.png", root/"mask.png"
            Image.new("RGB", (400, 400)).save(source)
            Image.fromarray(self.human.astype(np.uint8)*6).save(mask)
            frame = dict(self.frame, sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                         mask=mask.name, mask_sha256=hashlib.sha256(mask.read_bytes()).hexdigest())
            annotations = valid/"_annotations.coco.json"
            annotations.write_text(json.dumps(dict(images=[frame], annotations=[self.ann])))
            digest = hashlib.sha256(annotations.read_bytes()).hexdigest()
            with patch.object(src, "ANNOTATIONS", digest):
                with self.assertRaisesRegex(ValueError, "population"):
                    list(src.select(root, root))
                for path in (source, mask, annotations):
                    original = path.read_bytes()
                    path.write_bytes(original+b"changed")
                    with self.assertRaisesRegex(ValueError, "SHA-256"):
                        next(src.select(root, root))
                    path.write_bytes(original)
