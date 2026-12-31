"""Offline v0.4.0 head transfer, target masking and portable checkpoint checks."""

import hashlib
import json
import unittest
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PIL import Image

from volokitin_vision import load_model
from volokitin_vision.datasets import load_dataset


@unittest.skipUnless(find_spec("torch") and find_spec("torchvision"), "Install the field extra")
class Field04Training(unittest.TestCase):
    def setUp(self):
        import torch

        from volokitin_vision.detectors.field.v04.model import FieldNet

        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.set_num_threads(1)
        torch.random.default_generator.manual_seed(301)
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.net = FieldNet(2)
        self.names = ["person", "apple"]

    def source(self):
        import torch

        self.parent = self.root / "source.pt"
        torch.save(
            {
                "format": "vv-field-0.4.0",
                "version": "0.4.0",
                "categories": [(1, "person"), (53, "apple")],
                "state": self.net.state_dict(),
            },
            self.parent,
        )
        return load_model("field", device="cpu", checkpoint=self.parent)

    def dataset(self, *, crowd=False):
        for split, color in (("train", "red"), ("valid", "blue")):
            folder = self.root / split
            folder.mkdir()
            Image.new("RGB", (640, 320), color).save(folder / "frame.png")
            data = {
                "images": [
                    {
                        "id": 4,
                        "width": 640,
                        "height": 320,
                        "file_name": "frame.png",
                        "scene_id": split,
                    }
                ],
                "categories": [{"id": 37, "name": "person"}, {"id": 0, "name": "parcel"}],
                "annotations": [
                    {"id": 1, "image_id": 4, "category_id": 37, "bbox": [8, 24, 40, 64]},
                    {"id": 2, "image_id": 4, "category_id": 0, "bbox": [72, 32, 32, 48]},
                    {"id": 3, "image_id": 4, "category_id": 37, "bbox": [150, 100, 1, 4]},
                    {
                        "id": 4,
                        "image_id": 4,
                        "category_id": 0,
                        "bbox": [200, 8, 120, 80],
                        "iscrowd": int(crowd),
                    },
                ],
            }
            (folder / "_annotations.coco.json").write_text(json.dumps(data))

    def test_exact_name_transfer_and_frozen_statistics(self):
        import torch

        from volokitin_vision.detectors.field.v04.train import _transfer

        trained = _transfer(self.net, self.names, [(1, "Person"), (37, "person")])
        for before, after in zip(self.net.heads, trained.heads, strict=True):
            old, new = before.semantic[-1], after.semantic[-1]
            self.assertTrue(torch.equal(old.weight[0], new.weight[1]))
            self.assertFalse(torch.equal(old.weight[0], new.weight[0]))
            self.assertEqual(float(new.bias[0].detach()), -5.0)
        for key, param in trained.named_parameters():
            self.assertEqual(param.requires_grad, key.startswith("heads."), key)
        self.assertFalse(
            any(m.training for m in trained.modules() if isinstance(m, torch.nn.BatchNorm2d))
        )
        self.assertTrue(self.net.training)

    def test_report_names_a_release_parent(self):
        from volokitin_vision.detectors.field import v04

        self.dataset(crowd=False)
        self.source()
        digest = hashlib.sha256(self.parent.read_bytes()).hexdigest()
        with patch.dict(v04.RELEASES, {digest: "0.5.0"}):
            source = load_model("field", device="cpu", checkpoint=self.parent)
            self.assertEqual(source.adapter.version, "0.5.0")
            run = source.train(self.root, 1, self.root / "out", require_groups=True)
        report = json.loads(run.report.read_text())
        self.assertEqual((report["version"], report["parent_version"]), ("custom", "0.5.0"))
        config = json.loads((run.checkpoint.parent / "config.json").read_text())
        self.assertEqual((config["version"], config["parent_version"]), ("custom", "0.5.0"))
        self.assertEqual(run.model.adapter.version, "custom")

    def test_fit_and_reload_without_parent_checkpoint(self):
        import torch

        self.dataset(crowd=True)
        with self.assertRaisesRegex(ValueError, "iscrowd"):
            load_dataset(self.root)
        source = self.source()
        run = source.train(self.root, 1, self.root / "out", require_groups=True)
        report = json.loads(run.report.read_text())
        self.assertEqual(report["parent_sha256"], source.adapter.weights_sha256)
        self.assertEqual(
            report["checkpoint_sha256"], hashlib.sha256(run.checkpoint.read_bytes()).hexdigest()
        )
        self.assertEqual(report["settings"]["lr"], 0.0003)
        self.assertEqual(report["copied_classes"], ["person"])
        # The trained file is no release, and neither is this parent.
        self.assertEqual((report["version"], report["parent_version"]), ("custom", "custom"))
        self.assertEqual(run.model.adapter.version, "custom")
        config = json.loads((run.checkpoint.parent / "config.json").read_text())
        self.assertEqual((config["version"], config["parent_version"]), ("custom", "custom"))
        self.assertEqual(report["steps"], 1)
        self.assertGreater(report["history"][0]["valid_loss"], 0)
        packet = torch.load(run.checkpoint, weights_only=True, map_location="cpu")
        self.assertEqual(set(packet), {"format", "version", "categories", "state"})
        self.assertEqual(packet["format"], "vv-field-0.4.0")
        self.assertEqual(packet["version"], "0.4.0")
        self.assertEqual(packet["categories"], [(0, "parcel"), (37, "person")])
        self.parent.unlink()
        trained = load_model("field", checkpoint=run.checkpoint, device="cpu")
        self.assertEqual(trained.categories, run.model.categories)
        self.assertEqual([c.category_id for c in trained.categories], [0, 37])
        torch.testing.assert_close(
            self.net.state_dict(), source.adapter.net.state_dict(), rtol=0, atol=0
        )
        for name, old in self.net.state_dict().items():
            if not name.startswith("heads.") or "running_" in name:
                self.assertTrue(torch.equal(old, packet["state"][name]), name)
        self.assertFalse(
            torch.equal(
                self.net.heads[0].semantic[-1].bias[0],
                trained.adapter.net.heads[0].semantic[-1].bias[1],
            )
        )

    def test_targets_mask_crowds_tiny_objects_and_padding(self):
        from volokitin_vision.detectors.field.v04.learn import assign
        from volokitin_vision.detectors.field.v04.train import _example

        self.dataset(crowd=True)
        frame = load_dataset(self.root, allow_crowd=True).train[0]
        self.assertEqual(frame.crowd, (False, False, False, True))
        pixels, targets = _example(frame, {0: 0, 37: 1})
        self.assertEqual(tuple(pixels[500, 300]), (114, 114, 114))
        self.assertEqual(targets[0].tolist(), [0, 0, 0, 640, 320, 0])
        self.assertEqual(targets[1].tolist(), [1, 8, 24, 48, 88, 1])
        self.assertEqual(targets[1:5, 5].tolist(), [1, 1, 2, 2])
        valid, rows = assign(targets, 640)
        self.assertEqual(set(rows[:, 2]), {0, 1})
        self.assertTrue(valid[0])
        self.assertFalse(valid[5 * 160 + 60])  # crowd
        self.assertFalse(valid[25 * 160 + 37])  # tiny
        self.assertFalse(valid[80 * 160])  # padding

    def test_annotations_have_a_hard_limit_and_pixels_are_rechecked(self):
        from volokitin_vision.detectors.field.v04.train import _example

        self.dataset()
        frame = load_dataset(self.root).train[0]
        with self.assertRaisesRegex(ValueError, "256"):
            _example(replace(frame, boxes=frame.boxes * 65), {0: 0, 37: 1})
        Image.new("RGB", (640, 320), "black").save(frame.path)
        with self.assertRaisesRegex(ValueError, "pixels changed"):
            _example(frame, {0: 0, 37: 1})

    def test_missing_training_class_and_invalid_options_leave_no_artifacts(self):
        self.dataset(crowd=True)
        labels = self.root / "train/_annotations.coco.json"
        data = json.loads(labels.read_text())
        data["annotations"][1]["iscrowd"] = 1
        labels.write_text(json.dumps(data))
        source = self.source()
        out = self.root / "run"
        for options, message in (
            ({"input_size": 384}, "640"),
            ({"tile_size": 512}, "tiling"),
            ({}, "category IDs"),
        ):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, message):
                source.train(self.root, 1, out, **options)
            self.assertFalse(out.exists())
