"""CPU tests for the standalone VV Field decoder checkpoint and photo CLI."""

import hashlib
import json
import tempfile
import unittest
import warnings
from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image


@unittest.skipUnless(
    find_spec("torch") and find_spec("torchvision"), "Requires Field dependencies"
)
class DecoderBundleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        from benchmarks import field_decoder_bundle, field_decoder_fit

        cls.t = torch
        cls.b = field_decoder_bundle
        cls.fit = field_decoder_fit
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)

    def setUp(self):
        self.enterContext(self.t.random.fork_rng(devices=[]))
        self.t.random.default_generator.manual_seed(1955)
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.file = self.root / "model.zip"
        self.recipe = {
            "views": [[1.0, 0]],
            "quality": 1.0,
            "iou": 0.52,
            "vote": 0.6,
            "power": 3.0,
        }
        self.config = {
            "format": self.b.FORMAT,
            "mode": "joint",
            "head": hashlib.sha256(b"head").hexdigest(),
            "parent": hashlib.sha256(b"parent").hexdigest(),
        }

    def archive(self, config, parent=b"parent", head=b"head", extra=None):
        with ZipFile(self.file, "w") as archive:
            archive.writestr("config.json", config)
            archive.writestr("head.pt", head)
            archive.writestr("parent.pt", parent)
            if extra:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    archive.writestr(extra, b"unexpected")

    def test_bad_archive_and_checksums_fail_before_reading_tensors(self):
        with patch.object(self.b.data, "adapter_for") as load:
            cfg = json.dumps(self.config)
            for kwargs in (
                {"extra": "parent.pt"},
                {"extra": "../weights"},
                {"extra": "notes.txt"},
                {"head": b""},
                {"parent": b"changed"},
                {"head": b"other"},
                {"head": bytes(self.b.LIMITS["head.pt"] + 1)},
            ):
                self.archive(cfg, **kwargs)
                with self.assertRaises(ValueError):
                    self.b.load(self.file)
            for invalid in (
                "null",
                "[]",
                cfg + " " * 4096,
                '{"mode": "joint",' + cfg[1:],
                json.dumps({**self.config, "missing": True}),
                json.dumps({**self.config, "mode": "other"}),
                json.dumps({**self.config, "format": "foreign"}),
                json.dumps({**self.config, "head": "invalid"}),
            ):
                self.archive(invalid)
                with self.assertRaises(ValueError):
                    self.b.load(self.file)
            self.file.write_bytes(b"damaged")
            with self.assertRaises(ValueError):
                self.b.load(self.file)
            load.assert_not_called()

    def test_export_refuses_wrong_or_nonfinite_decoder_and_preserves_destinations(self):
        parent = self.root / "parent.pt"
        parent.write_bytes(b"parent")
        head = self.root / "head.pt"
        adapter = SimpleNamespace(
            recipe=self.recipe, weights_sha256=self.config["parent"]
        )
        state = self.b.decoder.Decoder("metadata").state_dict()
        record = {
            "format": self.fit.FORMAT,
            "parent_sha256": self.config["parent"],
            "kind": "metadata",
            "recipe": self.recipe,
            "state": state,
        }
        for update in (
            {"parent_sha256": "0" * 64},
            {"kind": "local"},
            {"recipe": {**self.recipe, "vote": 0.3}},
            {
                "state": {
                    **state,
                    "classes.weight": state["classes.weight"] + self.t.nan,
                }
            },
        ):
            self.t.save({**record, **update}, head)
            with (
                patch.object(self.b.data, "adapter_for", return_value=adapter),
                self.assertRaises(ValueError),
            ):
                self.b.export(parent, head, "scores", self.file)
            self.assertEqual(set(self.root.iterdir()), {head, parent})
        self.file.write_bytes(b"preserve")
        with self.assertRaises(FileExistsError):
            self.b.export(parent, head, "scores", self.file)
        self.assertEqual(self.file.read_bytes(), b"preserve")

    def test_cpu_zip_matches_live_640_pass_after_removing_sources(self):
        t, b = self.t, self.b
        parent = self.root / "base.pt"
        head = self.root / "context.pt"
        ids = [cid for cid, _ in b.data.VOCAB]
        names = tuple(name for _, name in b.data.VOCAB)
        net = b.data.multi.Wide(names).eval()
        t.save(
            {
                "format": b.data.multi.WIDE_FORMAT,
                "names": names,
                "category_ids": ids,
                "step": 19,
                "recipe": self.recipe,
                "state": net.state_dict(),
            },
            parent,
        )
        decoder = b.decoder.Decoder("context").eval()
        with t.no_grad():
            decoder.prediction[-1].weight.normal_(0, 0.01)
            decoder.prediction[-1].bias.copy_(t.tensor([0.6, 0.1, 0.2, -0.3, -0.1]))
        t.save(
            {
                "format": self.fit.FORMAT,
                "kind": decoder.kind,
                "parent_sha256": b.sha(parent),
                "recipe": self.recipe,
                "state": decoder.state_dict(),
            },
            head,
        )
        image = Image.new("RGB", (1921, 1207), (123, 134, 145))
        with t.inference_mode():
            data = b.data.adapter_for(parent, "cpu")
            rows, visual = b.data.extract(
                data, [image.size], [b.data.rgb_tensor(image)]
            )
            rows = t.from_numpy(rows)
            output = decoder(rows, t.from_numpy(visual))
            expected = b.decoder.results(rows, output, [image.size], "joint")[0]
        digest = b.export(parent, head, "joint", self.file)
        self.assertEqual(digest, b.sha(self.file))
        with ZipFile(self.file) as archive:
            self.assertEqual(
                set(archive.namelist()), {"parent.pt", "head.pt", "config.json"}
            )
            meta = json.loads(archive.read("config.json"))
            self.assertEqual(meta["parent"], b.sha(parent))
            self.assertEqual(meta["head"], b.sha(head))
        parent.unlink()
        head.unlink()
        with patch("socket.socket.connect", side_effect=AssertionError):
            model = b.load(self.file)
        self.assertEqual(model.mode, "joint")
        self.assertEqual(model.ids, ids)
        self.assertEqual(model.params, b.decoder.count(net) + b.decoder.count(decoder))
        self.assertFalse(model.head.training or model.parent.net.training)
        self.assertTrue(all(p.device.type == "cpu" for p in model.head.parameters()))
        self.assertTrue(all(p.dtype == t.float32 for p in model.head.parameters()))
        calls = []
        handle = model.parent.net.stem.register_forward_pre_hook(
            lambda _, inp: calls.append(tuple(inp[0].shape))
        )
        try:
            result = model.predict_frame(image)
            model.synchronize()
        finally:
            handle.remove()
        self.assertEqual(calls, [(1, 3, 640, 640)])
        np.testing.assert_array_equal(result, expected)
        self.assertTrue(0 < len(result) <= 100)
        self.assertTrue((result[1:, 5] <= result[:-1, 5]).all())
        self.assertTrue((result[:, :2] >= 0).all())
        self.assertTrue((result[:, 2:4] <= image.size).all())
        self.assertTrue((result[:, 2:4] > result[:, :2]).all())
        self.assertGreater(result[:, 2:4].max(), 640)
        cutoff = float(result[0, 5])
        self.assertEqual(model.predict_frame(image, cutoff).shape, (0, 6))
        for score in (-0.1, 2, np.nan, np.inf):
            with self.assertRaises(ValueError):
                model.predict_frame(image, score)

    def test_predict_orientation_json_and_overlay_are_published_together(self):
        photo = self.root / "scene.jpg"
        exif = Image.Exif()
        exif[274] = 6
        Image.new("RGB", (18, 30)).save(photo, exif=exif)
        self.file.write_bytes(b"model")
        output = self.root / "detections.json"
        preview = self.root / "overlay.png"
        argv = [
            "predict",
            "--image",
            str(photo),
            "--checkpoint",
            str(self.file),
            "--threshold",
            "0.5",
            "--image-id",
            "83",
            "--output",
            str(output),
            "--overlay",
            str(preview),
        ]

        def detector(image, threshold):
            self.assertEqual(image.size, (30, 18))
            self.assertEqual(threshold, 0.5)
            return np.array([[1, 3, 20, 12, 0, 0.75]], np.float32)

        obj = SimpleNamespace(
            parent=SimpleNamespace(
                categories=[SimpleNamespace(category_id=90, name="object")],
                device="cpu",
            ),
            predict_frame=detector,
        )
        with patch.object(self.b, "load", return_value=obj) as load:
            for invalid in (photo, photo.with_name("SCENE.JPG"), self.file, output):
                with self.assertRaises((ValueError, FileExistsError)):
                    self.b.main([*argv[:-1], str(invalid)])
            load.assert_not_called()
            with (
                patch.object(self.b.Result, "render_overlay", side_effect=OSError),
                self.assertRaises(OSError),
            ):
                self.b.main(argv)
            self.assertFalse(preview.exists() or output.exists())
            text = StringIO()
            with redirect_stdout(text):
                self.b.main(argv)
        self.assertEqual(json.loads(text.getvalue()), json.loads(output.read_bytes()))
        self.assertEqual(
            json.loads(text.getvalue()),
            [{"image_id": 83, "category_id": 90, "bbox": [1, 3, 19, 9], "score": 0.75}],
        )
        with Image.open(preview) as overlay:
            self.assertEqual(overlay.size, (30, 18))
        self.assertEqual(self.file.read_bytes(), b"model")
        with Image.open(photo) as original:
            self.assertEqual(original.size, (18, 30))
