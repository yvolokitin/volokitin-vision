"""Full-object training views augment the grid only where coverage would fail."""
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from PIL import Image

from volokitin_vision.datasets import load_dataset, prepare


class TrainingTileTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.output = self.root / "tiles"

    def prepare_examples(self, boxes, *, size=(240, 160), **options):
        for split, color in (("train", "red"), ("valid", "blue")):
            folder = self.root / split
            folder.mkdir()
            image = Image.new("RGB", size, color)
            image.putpixel((40, 40), (15, 30, 45))
            image.save(folder / "frame.png")
            data = {
                "images": [dict(id=11, file_name="frame.png", width=size[0], height=size[1], scene_id=split)],
                "categories": [dict(id=7, name="foreground"), dict(id=42, name="background")],
                "annotations": [dict(id=i, image_id=11, category_id=cid, bbox=box)
                                for i, (cid, box) in enumerate(boxes, 1)],
            }
            (folder / "_annotations.coco.json").write_text(json.dumps(data))
        prepare(load_dataset(self.root), self.output, tile_size=48, overlap=0, **options)
        self.splits = json.loads((self.output / "manifest.json").read_text())["splits"]
        self.train = self.splits["train"]
        self.data = json.loads((self.output / "train/_annotations.coco.json").read_text())

    def test_large_objects_share_native_context_and_keep_small_labels(self):
        self.prepare_examples([(42, [20, 10, 170, 140]), (42, [0, 0, 240, 160]), (7, [35, 35, 10, 10])])
        for split in ("train", "valid"):
            rows = self.splits[split]
            source, = rows["sources"]
            self.assertEqual(source["fully_excluded_ids"], [])
            self.assertEqual(source["recovered_annotation_ids"], [1, 2])
            self.assertEqual(rows["coverage"]["recovered"], 2)
            self.assertEqual(rows["coverage"]["context_windows"], 1)
            self.assertEqual(rows["coverage"]["omitted_negative_windows"], 19)
            positive, full = rows["tiles"]
            self.assertEqual(positive["source_annotation_ids"], [3])
            self.assertEqual(full["source_annotation_ids"], [1, 2, 3])
            self.assertEqual(full["crop_xyxy"], [0, 0, 240, 160])
            with Image.open(self.output / split / positive["file_name"]) as crop:
                self.assertEqual(crop.getpixel((40, 40)), (15, 30, 45))
                self.assertEqual(crop.getpixel((0, 0)), (128, 128, 128))
            with Image.open(self.output / split / full["file_name"]) as saved:
                with Image.open(self.root / split / "frame.png") as original:
                    self.assertEqual(saved.size, original.size)
                    self.assertEqual(saved.tobytes(), original.tobytes())
        labels = [a for a in self.data["annotations"] if a["image_id"] == 2]
        self.assertEqual([a["category_id"] for a in labels], [1, 1, 0])
        self.assertEqual([a["bbox"] for a in labels], [[20, 10, 170, 140], [0, 0, 240, 160], [35, 35, 10, 10]])

    def test_filter_subpixel_targets_per_crop_without_losing_native_neighbor(self):
        self.prepare_examples([(42, [0, 0, 240, 160]), (7, [35, 35, 3, 5]),
                               (7, [10, 10, 5, 4])], input_size=48)
        grid, context = self.train["tiles"]
        self.assertEqual(grid["source_annotation_ids"], [2, 3])
        self.assertEqual(context["source_annotation_ids"], [1, 3])
        self.assertEqual(context["excluded"][0]["reason"], "subpixel_input")
        self.assertEqual(self.train["coverage"]["excluded_subpixel_input"], 0)
        self.assertEqual(json.loads((self.output / "manifest.json").read_text())["version"], 4)

    def test_subpixel_on_every_crop_is_reported_and_masked(self):
        with self.assertWarnsRegex(UserWarning, "input_size"):
            self.prepare_examples([(7, [5, 5, 1, 2]), (7, [10, 10, 2, 2])], input_size=24)
        self.assertEqual(self.train["sources"][0]["subpixel_input_ids"], [1])
        self.assertEqual(self.train["coverage"]["excluded_subpixel_input"], 1)
        self.assertEqual(self.train["coverage"]["excluded_min_side"], 0)
        first = self.train["tiles"][0]
        self.assertEqual(first["source_annotation_ids"], [2])
        with Image.open(self.output / "train" / first["file_name"]) as crop:
            self.assertEqual(crop.getpixel((5, 5)), (128, 128, 128))

    def test_fractional_target_at_frame_edge_obeys_strict_visibility(self):
        self.prepare_examples([(7, [206.25, 68.5, 33.75, 91.5])], min_visibility=1, include_valid=False)
        self.assertFalse((self.output / "valid").exists())
        self.assertEqual(self.splits["valid"]["tiles"], [])
        extra, = [t for t in self.train["tiles"] if t.get("recovered_annotation_ids")]
        x, y, r, b = extra["crop_xyxy"]
        self.assertEqual((r, b), (240, 160))
        ann, = self.data["annotations"]
        self.assertEqual(ann["bbox"], [206.25 - x, 68.5 - y, 33.75, 91.5])
        self.assertTrue(any(not t["source_annotation_ids"] for t in self.train["tiles"]))

    def test_minimum_side_remains_a_source_constraint(self):
        with self.assertWarnsRegex(UserWarning, "min_side"):
            self.prepare_examples([(42, [0, 0, 130, 110]), (7, [210, 0, 2, 30])], min_side=50)
        self.assertEqual(self.train["sources"][0]["fully_excluded_ids"], [2])
        self.assertEqual(self.train["coverage"]["excluded_min_side"], 1)
        self.assertEqual(self.train["sources"][0]["recovered_annotation_ids"], [1])

    def test_normal_coverage_preserves_the_original_grid(self):
        self.prepare_examples([(7, [30, 25, 20, 20])])
        self.assertEqual(self.train["coverage"]["context_windows"], 0)
        self.assertEqual(self.train["coverage"]["omitted_negative_windows"], 0)
        self.assertEqual(len(self.data["images"]), 20)
        ann, = self.data["annotations"]
        self.assertEqual(ann["bbox"], [30, 25, 18, 20])

    @unittest.skipUnless(find_spec("rfdetr") and find_spec("torch"), "Install train extra")
    def test_rfdetr_sample_normalizes_each_window_before_batching(self):
        import torch
        from volokitin_vision.detectors.rfdetr.fit import _sample

        self.prepare_examples([(42, [0, 0, 240, 160]), (7, [35, 35, 10, 10])], include_valid=False)
        model = SimpleNamespace(means=[0.] * 3, stds=[1.] * 3)
        samples = []
        for image in self.data["images"]:
            labels = [a for a in self.data["annotations"] if a["image_id"] == image["id"]]
            samples.append(_sample(self.output / "train", image, labels, model, "cpu", 320))
        self.assertEqual(torch.stack([x for x, _ in samples]).shape, (2, 3, 320, 320))
        self.assertEqual(samples[1][1]["labels"].tolist(), [1, 0])
        self.assertEqual(samples[1][1]["boxes"][0].tolist(), [.5, .5, 1., 1.])
