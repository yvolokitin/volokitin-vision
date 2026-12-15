"""Cross-check candidate features and transfer without any external data."""

import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image


@unittest.skipUnless(
    find_spec("torch") and find_spec("torchvision"), "Install field extra"
)
class ContourTests(unittest.TestCase):
    def setUp(self):
        import torch

        from benchmarks import field_candidate as candidate
        from benchmarks import field_contour as contour
        from benchmarks import field_contour_lab as lab

        self.t = torch
        self.c = contour
        self.lab = lab
        self.can = candidate
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.d = np.array([[0, 0, 20, 20, 0, 0.7], [2, 4, 50, 54, 1, 0.6]], np.float32)

    def test_linear_plane_evaluates_exactly_at_pixel_centres(self):
        y, x = np.mgrid[0:192, 0:192].astype(np.float32)
        plane = np.stack((x, y), axis=-1) * 4 + 2 - 64
        result = self.c.sample_map(plane, self.d[:, :4], 4)
        for k, (l, t, r, b, _, _) in enumerate(self.d):
            for i, a in enumerate((-0.1, 0.1, 0.5, 0.9, 1.1)):
                for j, u in enumerate((-0.1, 0.1, 0.5, 0.9, 1.1)):
                    np.testing.assert_allclose(
                        result[k, i, j],
                        [l + u * (r - l), t + a * (b - t)],
                        atol=0.00002,
                    )

    def test_pyramid_level_and_padding(self):
        boxes = np.array(
            [[10, 10, 10 + n, 10 + n] for n in (30, 55, 115, 300)], np.float32
        )
        maps = [
            self.t.full((1, c, 192 >> i, 192 >> i), i + 1, dtype=self.t.float32)
            for i, c in enumerate(self.c.CHANNELS)
        ]
        pixels, levels = self.c.gather(maps, boxes)
        self.assertEqual(list(levels), list(range(4)))
        for k, c in enumerate(self.c.CHANNELS):
            np.testing.assert_array_equal(pixels[k, :, :, :c], k + 1)
            np.testing.assert_array_equal(pixels[k, :, :, c:], 0)
        with self.assertRaises(ValueError):
            self.c.gather(maps[:3], boxes)

    def test_initial_model_keeps_boxes_and_separate_interventions(self):
        net = self.c.Contour().eval()
        self.assertLessEqual(
            9838084 + sum(p.numel() for p in net.parameters()), 10000000
        )
        args = (
            self.d,
            np.ones((2, 36), np.float32),
            np.zeros((2, 5, 5, 96), np.float16),
            np.array([0, 1]),
            (60, 60),
        )
        r = self.lab.refine(net, *args)
        for arm in r.values():
            np.testing.assert_allclose(arm, self.d, atol=1.0e-6)
        with self.t.no_grad():
            net.readout[-1].bias.fill_(1)
        r = self.lab.refine(net, *args)
        np.testing.assert_array_equal(r["scores"][:, :5], self.d[:, :5])
        np.testing.assert_array_equal(r["geometry"][:, 5], self.d[:, 5])
        self.assertGreater(r["joint"][0, 0], self.d[0, 0])
        self.assertGreater(r["joint"][0, 5], self.d[0, 5])

    def test_live_removes_hooks_on_error(self):
        from types import SimpleNamespace

        net = SimpleNamespace(heads=[self.t.nn.Identity() for _ in range(4)])
        with (
            patch.object(self.c.decode, "proposals", side_effect=RuntimeError("test")),
            self.assertRaises(RuntimeError),
        ):
            self.c.live_inputs(SimpleNamespace(net=net), Image.new("RGB", (640, 640)))
        for layer in net.heads:
            self.assertFalse(layer._forward_pre_hooks)

    def test_regression_ablation_preserves_near_misses_and_first_matches(self):
        manifest = {"categories": [[3, "car"]], "images": [[7, 40, 40]]}
        data = {
            "annotations": [{"image_id": 7, "category_id": 3, "bbox": [0, 0, 20, 20]}]
        }
        boxes = np.array(
            [
                [
                    [0, 0, 20, 20, 0, 0.9],
                    [0, 0, 20, 18, 0, 0.8],
                    [0, 0, 20, 9, 0, 0.7],
                ]
            ],
            np.float32,
        )
        inputs = (manifest, boxes, [3], data)
        reference = self.lab.truth(*inputs)
        ablation = self.lab.truth(*inputs, skip_duplicates=True)
        np.testing.assert_allclose(reference[0, :, 1], [1, 0.9, 0.45])
        reference[0, 1, 1] = 0
        np.testing.assert_array_equal(ablation, reference)

    def test_mismatched_correction_does_not_load(self):
        file = self.folder / "foreign.pt"
        self.t.save({"format": self.c.FORMAT, "parent_sha256": "a", "recipe": {}}, file)
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            self.lab.restore(file, "b", {})

    def test_bad_checkpoint_digest_fails_before_load(self):
        file = self.folder / "bad.zip"
        with ZipFile(file, "w") as archive:
            archive.writestr("parent.pt", b"data")
            archive.writestr("head.pt", b"data")
            archive.writestr(
                "config.json",
                json.dumps(
                    {"format": self.can.FORMAT, "mode": "post100", "parent": "wrong"}
                ),
            )
        with (
            patch.object(self.can, "load_model") as create,
            self.assertRaisesRegex(ValueError, "content"),
        ):
            self.can.load(file, "cpu")
        create.assert_not_called()
