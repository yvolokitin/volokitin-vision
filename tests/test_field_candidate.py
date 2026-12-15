"""Offline regression tests for the portable VV Field research bundle."""

import hashlib
import json
import tempfile
import unittest
import warnings
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image


@unittest.skipUnless(
    find_spec("torch") and find_spec("torchvision"), "Requires field extra"
)
class CandidateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        from benchmarks import field_candidate
        from volokitin_vision.detectors.field import multi

        cls.torch = torch
        cls.can = field_candidate
        cls.multi = multi
        cls.addClassCleanup(torch.set_rng_state, torch.get_rng_state())
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        torch.default_generator.manual_seed(17)
        cls.recipe = {
            "views": [[1.0, 0]],
            "quality": 1.0,
            "iou": 0.52,
            "vote": 0.6,
            "power": 3.0,
        }

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.output = self.root / "candidate.zip"
        self.meta = {
            "format": self.can.FORMAT,
            "mode": "post100",
            "parent": hashlib.sha256(b"parent").hexdigest(),
            "head": hashlib.sha256(b"head").hexdigest(),
        }

    def test_comparison_reverses_order_and_excludes_warmup(self):
        paths = [self.root / f"{i}.jpg" for i in range(6)]
        for path in paths:
            Image.new("RGB", (4, 5)).save(path)
        adapter = SimpleNamespace(
            net=None, recipe=self.recipe, synchronize=lambda: None
        )

        def candidate(mode):
            return SimpleNamespace(
                meta={**self.meta, "mode": mode},
                parent=adapter,
                predict_frame=lambda image, cutoff: [],
            )

        a = candidate("letterbox100")
        b = candidate("compact100")
        with patch.object(
            self.can.decode, "infer", return_value=np.zeros((0, 6))
        ) as run:
            result = self.can.compare(a, b, paths)
        self.assertEqual(run.call_count, 20)
        self.assertEqual(len(result["rows"]), 36)
        for record in result["summary"].values():
            self.assertEqual(record["frames"], 12)
        for path in paths:
            labels = [r["model"] for r in result["rows"] if r["image"] == path.name]
            self.assertEqual(labels[:3], labels[3:][::-1])
        b.meta["parent"] = "other"
        with self.assertRaisesRegex(ValueError, "parent"):
            self.can.compare(a, b, paths)

    def bundle(self, config, parent=b"parent", head=b"head", extra=None):
        with ZipFile(self.output, "w") as archive:
            archive.writestr("config.json", config)
            archive.writestr("parent.pt", parent)
            archive.writestr("head.pt", head)
            if extra:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    archive.writestr(extra, b"other")

    def test_bad_contents_fail_before_reading_tensors(self):
        for change in (
            {"parent": b"changed"},
            {"head": b"changed"},
            {"head": b""},
            {"head": bytes(2**20 + 1)},
            {"extra": "parent.pt"},
            {"extra": "../weights"},
            {"extra": "README.md"},
        ):
            with (
                self.subTest(change=tuple(change)),
                patch.object(self.can, "load_model") as load,
            ):
                self.bundle(json.dumps(self.meta), **change)
                with self.assertRaises(ValueError):
                    self.can.load(self.output, "cpu")
                load.assert_not_called()

    def test_reject_ambiguous_or_incomplete_config_before_model_load(self):
        config = json.dumps(self.meta)
        missing = dict(self.meta)
        del missing["head"]
        for raw in (
            "[]",
            "null",
            "{",
            config + " " * 4096,
            json.dumps(missing),
            json.dumps(dict(self.meta, mode="unknown")),
            json.dumps(dict(self.meta, format="another-format")),
            '{"mode":"letterbox100",' + config[1:],
        ):
            with (
                self.subTest(config=raw[:90]),
                patch.object(self.can, "load_model") as load,
            ):
                self.bundle(raw)
                with self.assertRaises(ValueError):
                    self.can.load(self.output, "cpu")
                load.assert_not_called()

    def test_contour_rejects_three_level_parent_at_load(self):
        self.bundle(json.dumps(dict(self.meta, mode="contour")))
        adapter = SimpleNamespace(
            recipe=self.recipe,
            categories=self.can.COCO,
            architecture=self.multi.FORMAT,
            net=self.torch.nn.Identity(),
        )
        with (
            patch.object(
                self.can, "load_model", return_value=SimpleNamespace(adapter=adapter)
            ),
            patch.object(
                self.can.visual, "restore", return_value=self.torch.nn.Identity()
            ),
            self.assertRaises(ValueError),
        ):
            self.can.load(self.output, "cpu")

    def test_export_is_atomic_and_refuses_a_mismatched_trained_head(self):
        parent = self.root / "parent.pt"
        parent.write_bytes(b"parent")
        adapter = SimpleNamespace(
            categories=self.can.COCO,
            recipe=self.recipe,
            architecture=self.multi.WIDE_FORMAT,
        )
        head = self.root / "head.pt"
        for wrong in (
            {"parent_sha256": "0" * 64, "recipe": self.recipe},
            {
                "parent_sha256": self.meta["parent"],
                "recipe": dict(self.recipe, iou=0.4),
            },
        ):
            self.torch.save({"format": self.can.field51.FORMAT, **wrong}, head)
            with (
                patch.object(
                    self.can,
                    "load_model",
                    return_value=SimpleNamespace(adapter=adapter),
                ),
                self.assertRaises(ValueError),
            ):
                self.can.export(parent, head, "post100", self.output)
            self.assertFalse(self.output.exists())
            self.assertEqual(set(self.root.iterdir()), {head, parent})
        self.output.write_bytes(b"old")
        with self.assertRaises(FileExistsError):
            self.can.export(parent, head, "post100", self.output)
        self.assertEqual(self.output.read_bytes(), b"old")

    def test_real_weights_round_trip_and_one_forward_after_sources_removed(self):
        torch = self.torch
        parent = self.root / "source.pt"
        head = self.root / "correction.pt"
        names = tuple(c.name for c in self.can.COCO)
        ids = [c.category_id for c in self.can.COCO]
        net = self.multi.Wide(names)
        # A nonzero correction makes omission of the learned weights observable.
        score_head = self.can.field51.Head(self.can.field51.WIDTH)
        with torch.no_grad():
            score_head.delta[-1].bias.fill_(0.5)
        torch.save(
            {
                "format": self.multi.WIDE_FORMAT,
                "names": names,
                "category_ids": ids,
                "step": 17,
                "recipe": self.recipe,
                "state": net.state_dict(),
            },
            parent,
        )
        torch.save(
            {
                "format": self.can.field51.FORMAT,
                "parent_sha256": self.can.digest(parent),
                "recipe": self.recipe,
                "state": score_head.state_dict(),
            },
            head,
        )
        digest = self.can.export(parent, head, "letterbox100", self.output)
        self.assertEqual(digest, self.can.digest(self.output))
        parent.unlink()
        head.unlink()
        model = self.can.load(self.output, "cpu")
        self.assertEqual(model.ids, ids)
        self.assertEqual(
            model.params,
            sum(p.numel() for m in (net, score_head) for p in m.parameters()),
        )
        self.assertFalse(model.head.training)
        image = Image.new("RGB", (192, 256), (11, 33, 55))
        calls = []
        handle = model.parent.net.register_forward_pre_hook(
            lambda _, inputs: calls.append(tuple(inputs[0].shape))
        )
        try:
            boxes = model.predict_frame(image)
        finally:
            handle.remove()
        self.assertEqual(calls, [(1, 3, 768, 768)])
        self.assertTrue(0 < len(boxes) <= 100)
        self.assertTrue(np.all(boxes[:-1, 5] >= boxes[1:, 5]))
        self.assertTrue(np.all(boxes[:, :2] >= 0))
        self.assertTrue(np.all(boxes[:, 2:4] <= image.size))
        self.assertTrue(np.all(boxes[:, 2:4] > boxes[:, :2]))
        raw = self.can.propose(model.parent, image, "letterbox")
        d, x = self.can.field51.prepare(raw, image.size, self.recipe)
        expected = self.can.field51.rerank(score_head.eval(), d[:100], x[:100])
        np.testing.assert_array_equal(boxes, expected)
        self.assertGreater(boxes[0, 5], d[0, 5])
        self.assertFalse(len(model.predict_frame(image, threshold=float(boxes[0, 5]))))
        for invalid in (Image.new("RGB", (641, 1)), image.convert("L")):
            with self.assertRaises(ValueError):
                model.predict_frame(invalid)
