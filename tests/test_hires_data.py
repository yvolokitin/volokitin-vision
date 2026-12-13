"""Small synthetic COCO splits, no downloads or model imports."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

from volokitin_vision.datasets import load_dataset, prepare
from volokitin_vision.detectors import Category


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


class CocoTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.output = self.root / "output"
        self.categories = [{"id": 42, "name": "blue fin"}, {"id": 7, "name": "red scale"}]
        for split, color in (("train", "red"), ("valid", "blue")):
            folder = self.root / split / "images"
            folder.mkdir(parents=True)
            Image.new("RGB", (10, 5), color).save(folder / "same_name.png")
            data = {
                "categories": self.categories if split == "train" else self.categories[::-1],
                "images": [{"id": 23, "file_name": "images/same_name.png", "width": 10, "height": 5}],
                "annotations": [
                    {"id": 9, "image_id": 23, "category_id": 42, "bbox": [3.75, 0, 3.5, 5]},
                    {"id": 8, "image_id": 23, "category_id": 7, "bbox": [6, 1, 4, 3]},
                ],
            }
            self.write(split, data)
        self.train = read(self.root / "train/_annotations.coco.json")
        self.valid = read(self.root / "valid/_annotations.coco.json")

    def write(self, split, data):
        (self.root / split / "_annotations.coco.json").write_text(json.dumps(data), encoding="utf-8")

    def test_sparse_ids_fragments_and_negative_frames(self):
        Image.new("L", (3, 5), 99).save(self.root / "train/bg.png")
        self.train["images"].append({"id": 78, "file_name": "bg.png", "width": 3, "height": 5})
        self.write("train", self.train)
        self.valid["annotations"] = []
        self.write("valid", self.valid)

        ds = load_dataset(self.root)
        self.assertEqual(ds.categories, (Category(7, "red scale", 0), Category(42, "blue fin", 1)))
        self.assertEqual(ds.train[0].boxes[0], (42, (3.75, 0, 7.25, 5)))
        self.assertEqual(ds.train[1].boxes, ())
        self.output.mkdir()
        prepare(ds, self.output, tile_size=6, overlap=2)
        classes = read(self.output / "classes.json")
        self.assertEqual(classes[1], {"category_id": 42, "name": "blue fin", "head_index": 1})
        tr = read(self.output / "train/_annotations.coco.json")
        self.assertEqual([c["id"] for c in tr["categories"]], [0, 1])
        self.assertEqual(len(tr["images"]), 3)
        self.assertEqual(
            [(a["image_id"], a["category_id"], a["bbox"], a["source_annotation_id"]) for a in tr["annotations"]],
            [(1, 1, [3.75, 0, 2.25, 5], 9), (2, 1, [0, 0, 3.25, 5], 9), (2, 0, [2, 1, 4, 3], 8)],
        )
        self.assertEqual(read(self.output / "valid/_annotations.coco.json")["annotations"], [])
        manifest = read(self.output / "manifest.json")["splits"]
        self.assertEqual(manifest["train"]["tiles"][1]["crop_xyxy"], [4, 0, 10, 5])
        self.assertEqual(manifest["train"]["tiles"][2]["source_annotation_ids"], [])
        self.assertEqual(manifest["valid"]["sources"][0]["file_name"], "valid/images/same_name.png")
        self.assertEqual(manifest["train"]["tiles"][2]["source_image_id"], 78)
        for split, first_pixel in (("train", (255, 0, 0)), ("valid", (0, 0, 255))):
            with Image.open(self.output / split / "00000001.png") as tile:
                self.assertEqual(tile.size, (6, 5))
                self.assertEqual(tile.getpixel((0, 0)), first_pixel)
        with self.assertRaises(FileExistsError):
            prepare(ds, self.output, 6, 2)

    def test_exif_orientation(self):
        image = Image.new("RGB", (5, 10), "green")
        exif = Image.Exif()
        exif[274] = 6
        image.putpixel((0, 0), (12, 45, 99))
        image.save(self.root / "train/images/same_name.png", exif=exif)
        prepare(load_dataset(self.root), self.output, 20, 1)
        with Image.open(self.output / "train/00000001.png") as saved:
            self.assertEqual(saved.size, (10, 5))
            self.assertEqual(saved.getpixel((9, 0)), (12, 45, 99))
            self.assertNotIn(274, saved.getexif())

    def test_duplicate_pixels_across_names_and_formats(self):
        Image.new("RGB", (10, 5), "red").save(self.root / "valid/different.bmp")
        self.valid["images"][0]["file_name"] = "different.bmp"
        self.write("valid", self.valid)
        with self.assertRaisesRegex(ValueError, "Identical train/valid pixels"):
            load_dataset(self.root)

    def test_shared_video_or_group(self):
        for key in ("group_id", "video_id", "sequence_id"):
            for split, data in (("train", self.train), ("valid", self.valid)):
                self.write(split, {**data, "images": [{**data["images"][0], key: 13}]})
            with self.assertRaisesRegex(ValueError, key):
                load_dataset(self.root)

    def test_invalid_images_and_dimensions(self):
        for changes in ({"file_name": "missing.png"}, {"file_name": "../valid/images/same_name.png"},
                        {"width": 9}, {"id": True}):
            self.write("train", {**self.train, "images": [{**self.train["images"][0], **changes}]})
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                load_dataset(self.root)

    def test_invalid_boxes_and_references(self):
        boxes = ([0, 0, 0, 3], [-1, 0, 1, 1], [1, 1, 10, 1], [1, 2, 3], [0, 0, float("nan"), 1],
                 [1, 1, 1, -2], [1, 1, True, 2])
        for changes in [*({"bbox": box} for box in boxes), {"image_id": 99}, {"category_id": 0},
                        {"iscrowd": 1}, {"ignore": 1}]:
            self.write("train", {**self.train, "annotations": [{**self.train["annotations"][0], **changes}]})
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                load_dataset(self.root)

    def test_inconsistent_categories_and_duplicate_ids(self):
        for key in ("images", "annotations", "categories"):
            self.write("train", {**self.train, key: self.train[key] * 2})
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "Duplicate"):
                load_dataset(self.root)
        self.train["categories"][0]["name"] = "new name"
        self.write("train", self.train)
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            load_dataset(self.root)

    def test_only_negative_training_data(self):
        self.write("train", {**self.train, "annotations": []})
        with self.assertRaisesRegex(ValueError, "at least one"):
            prepare(load_dataset(self.root), self.output, 10, 0)

    def test_incomplete_coverage_or_modified_source_does_not_publish(self):
        ds = load_dataset(self.root)
        with patch("volokitin_vision.datasets.tiles.grid", return_value=[(0, 0, 3, 5)]):
            with self.assertRaisesRegex(RuntimeError, "Uncovered"):
                prepare(ds, self.output, 6, 2)
        self.assertFalse(self.output.exists())
        Image.new("RGB", (10, 5), "red").save(ds.valid[0].path)
        with self.assertRaisesRegex(ValueError, "changed"):
            prepare(ds, self.output, 6, 2)
        self.assertFalse(self.output.exists())
