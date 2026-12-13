"""Adapter fit, atomic training output and an offline RF-DETR optimization step."""
import hashlib
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from volokitin_vision.datasets import load_dataset, prepare
from volokitin_vision.detectors.rfdetr import RFSmall, checkpoint_categories, load_checkpoint
from volokitin_vision.models.hires import Model


class Fixture(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.out = self.root / "run"
        for split, color in (("train", "red"), ("valid", "blue")):
            directory = self.root / split
            directory.mkdir()
            Image.new("RGB", (128, 64), color).save(directory / "frame.png")
            data = {
                "images": [dict(id=1, file_name="frame.png", width=128, height=64, scene_id=split)],
                "categories": [dict(id=42, name="object B"), dict(id=7, name="object A")],
                "annotations": [
                    dict(id=1, image_id=1, category_id=7, bbox=[20, 10, 30, 30]),
                    dict(id=2, image_id=1, category_id=42, bbox=[80, 20, 20, 25]),
                ],
            }
            self.write(split, data)
        self.train = json.loads((self.root / "train/_annotations.coco.json").read_text())

    def write(self, split, data):
        (self.root / split / "_annotations.coco.json").write_text(json.dumps(data))


class DataTests(Fixture):
    def test_fragment_masking_and_traceability(self):
        self.train["annotations"][0]["bbox"] = [63.999, 10, 30, 30]
        self.train["annotations"][1]["bbox"] = [62, 20, 10, 25]
        self.write("train", self.train)
        prepare(load_dataset(self.root), self.out, 64, 0)
        data = json.loads((self.out / "train/_annotations.coco.json").read_text())
        self.assertEqual([a["image_id"] for a in data["annotations"]], [2, 2])
        manifest = json.loads((self.out / "manifest.json").read_text())
        train = manifest["splits"]["train"]
        self.assertEqual(train["sources"][0]["fully_excluded_ids"], [])
        self.assertEqual([(i["source_annotation_id"], i["reason"]) for i in train["tiles"][0]["excluded"]],
                         [(1, "min_side"), (2, "min_visibility")])
        with Image.open(self.out / "train/00000001.png") as tile:
            self.assertEqual(tile.getpixel((63, 12)), (128, 128, 128))
            self.assertEqual(tile.getpixel((62, 12)), (255, 0, 0))
        with Image.open(self.out / "train/00000002.png") as tile:
            self.assertEqual(tile.getpixel((0, 12)), (255, 0, 0))

    def test_accepted_labels_take_priority_over_masks(self):
        self.train["annotations"][0]["bbox"] = [63.999, 10, 30, 30]
        self.train["annotations"][1]["bbox"] = [60, 20, 4, 25]
        self.write("train", self.train)
        prepare(load_dataset(self.root), self.out, 64, 0)
        with Image.open(self.out / "train/00000001.png") as tile:
            self.assertEqual(tile.getpixel((63, 12)), (128, 128, 128))
            self.assertEqual(tile.getpixel((63, 23)), (255, 0, 0))

    def test_bad_filter_or_no_targets_does_not_publish(self):
        ds = load_dataset(self.root)
        for args in (dict(min_visibility=-1), dict(min_side=0), dict(min_visibility=float("nan"))):
            with self.assertRaises(ValueError):
                prepare(ds, self.out, 64, 0, **args)
        with self.assertWarnsRegex(UserWarning, "no crop"), self.assertRaisesRegex(ValueError, "No training"):
            prepare(ds, self.out, 64, 0, min_side=31)
        self.assertFalse(self.out.exists())

    def test_split_group_policy(self):
        load_dataset(self.root, require_groups=True)
        self.train["images"][0]["scene_id"] = "valid"
        self.write("train", self.train)
        with self.assertRaisesRegex(ValueError, "Shared scene_id"):
            load_dataset(self.root)
        del self.train["images"][0]["scene_id"]
        self.train["images"][0]["group_id"] = 1
        self.write("train", self.train)
        with self.assertWarnsRegex(UserWarning, "scene separation"):
            load_dataset(self.root)
        with self.assertRaisesRegex(ValueError, "scene separation"):
            load_dataset(self.root, require_groups=True)

    def test_invalid_images_and_targets(self):
        ann = self.train["annotations"][0]
        self.write("train", {**self.train, "annotations": [{**ann, "bbox": [4, 4, 1e-9, 1e-9]}]})
        with self.assertRaisesRegex(ValueError, "one pixel"):
            load_dataset(self.root)
        self.write("train", {**self.train, "annotations": [ann, {**ann, "id": 3}]})
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            load_dataset(self.root)
        Image.new("RGB", (128, 64), "red").save(self.root / "train/copy.png")
        img = self.train["images"][0]
        self.write("train", {**self.train, "images": [img, {**img, "id": 3, "file_name": "copy.png"}]})
        with self.assertRaisesRegex(ValueError, "Duplicate image"):
            load_dataset(self.root)
        self.write("train", self.train)
        Image.new("I;16", (128, 64), 1000).save(self.root / "train/frame.png")
        with self.assertRaisesRegex(ValueError, "8-bit"):
            load_dataset(self.root)


class AdapterTests(Fixture):
    def test_interruption_then_retry_with_independent_format(self):
        class Custom:
            def fit(self, dataset, output_dir, settings):
                (output_dir / "model.pt").write_bytes(b"custom weights")
                if settings["seed"] == 1:
                    raise KeyboardInterrupt
                trained = Custom()
                trained.categories = dataset.categories
                return trained, {"format": "custom"}, {"steps": 1}

        with self.assertRaisesRegex(ValueError, "support training"):
            Model(object()).train(self.root, 1, self.out)
        model = Model(Custom())
        with self.assertRaises(KeyboardInterrupt):
            model.train(self.root, 1, self.out, seed=1)
        self.assertEqual({p.name for p in self.root.iterdir()}, {"train", "valid"})
        run = model.train(self.root, 1, self.out, seed=2)
        self.assertEqual(run.model.categories, load_dataset(self.root).categories)
        self.assertEqual(json.loads(run.report.read_text())["format"], "custom")
        self.assertEqual(run.checkpoint.read_bytes(), b"custom weights")
        with self.assertRaises(FileExistsError):
            model.train(self.root, 1, self.out, seed=1)
        self.assertEqual(run.checkpoint.read_bytes(), b"custom weights")


@unittest.skipUnless(find_spec("rfdetr") and find_spec("torch"), "Install the train extra for the real CPU fit test")
class RFTests(Fixture):
    def test_offline_step_and_checkpoint(self):
        import torch
        from rfdetr import RFDETRSmall

        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        # Match the production adapter without reading any starter weights.
        source = RFSmall.__new__(RFSmall)
        source.model = RFDETRSmall(device="cpu", pretrain_weights=None)
        source.settings = {}
        source.device, source.version, source.weights_sha256 = "cpu", "1.13.2", None
        before = source.model.model.model
        rng = torch.get_rng_state()
        deterministic = torch.are_deterministic_algorithms_enabled()
        run = Model(source).train(self.root, 1, self.out, tile_size=64, overlap=0, input_size=320)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(deterministic, torch.are_deterministic_algorithms_enabled())
        net = run.model.adapter.model.model.model
        self.assertEqual(len(run.model.categories), 2)
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(
            net.backbone.parameters(), before.backbone.parameters(), strict=True)))
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(
            net.transformer.decoder.parameters(), before.transformer.decoder.parameters(), strict=True)))
        self.assertNotEqual(before.class_embed.out_features, net.class_embed.out_features)
        report = json.loads(run.report.read_text())
        self.assertEqual(report["steps"], 1)
        self.assertGreater(report["classifier_max_abs_update"], 0)
        with run.checkpoint.open("rb") as stream:
            self.assertEqual(hashlib.file_digest(stream, "sha256").hexdigest(), report["checkpoint_sha256"])
        self.assertFalse((self.out / "tiles/valid").exists())
        manifest = json.loads((self.out / "tiles/manifest.json").read_text())
        self.assertEqual(len(manifest["splits"]["valid"]["sources"]), 1)
        self.assertEqual(checkpoint_categories(run.checkpoint), run.model.categories)
        loaded = RFSmall(checkpoint=run.checkpoint, device="cpu")
        self.assertEqual(loaded.settings, run.model.adapter.settings)
        self.assertEqual(loaded.settings["input_size"], 320)
        self.assertEqual(loaded.settings["tile_size"], 64)
        self.assertEqual(loaded.settings["overlap"], 0)
        restored = Model(loaded)
        stats = restored.predict(self.root / "valid/frame.png").stats
        self.assertEqual(stats["input_size"], 320)
        self.assertEqual(stats["windows"], [(0, 0, 64, 64), (64, 0, 128, 64)])
        with self.assertWarnsRegex(UserWarning, "tile_size"):
            override = restored.predict(self.root / "valid/frame.png", tile_size=128)
        self.assertEqual(override.stats["windows"], [(0, 0, 128, 64)])
        loaded.set_candidate_limit(500)
        self.assertEqual(loaded.max_detections, 500)
        self.assertEqual(loaded.num_queries, 300)
        frame = Image.new("RGB", (64, 64), "red")
        self.assertEqual(len(loaded.predict_batch([frame], 0)[0]), 500)
        with self.assertRaises(ValueError):
            loaded.set_candidate_limit(0)
        data = load_checkpoint(run.checkpoint)
        data["state_dict"] = {"bad": torch.tensor(float("nan"))}
        bad = self.root / "bad.pt"
        torch.save(data, bad)
        with self.assertRaisesRegex(ValueError, "non-finite"):
            RFSmall(checkpoint=bad, device="cpu")

    def test_truncated_or_foreign_checkpoint(self):
        for value in (b"", b"truncated", b"PK\x03\x04", b"\x80\x02G"):
            self.out.write_bytes(value)
            with self.assertRaisesRegex(ValueError, "--weights"):
                checkpoint_categories(self.out)
