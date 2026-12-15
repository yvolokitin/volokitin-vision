"""Verify geometry and provenance for single-view COCO resize experiments."""

import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image


@unittest.skipUnless(
    find_spec("torch") and find_spec("torchvision"), "Requires field extra"
)
class ResizeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from benchmarks import field_resize

        cls.exp = field_resize
        cls.recipe = {
            "views": [[1.0, 0]],
            "quality": 1.0,
            "iou": 0.52,
            "vote": 0.6,
            "power": 3.0,
        }
        cls.adapter = SimpleNamespace(
            net=object(), weights_sha256="hash", recipe=cls.recipe, device="cpu"
        )

    def test_one_forward_stretch_and_rounded_letterbox(self):
        for size in ((301, 500), (500, 301), (640, 301), (500, 500), (1, 640)):
            for mode in ("stretch", "letterbox", "compact"):
                with self.subTest(size=size, mode=mode):
                    image = Image.new("RGB", size)
                    w, h = self.exp.dimensions(size, mode)
                    self.assertEqual(max(w, h), 640)
                    self.assertGreater(min(w, h), 0)
                    if mode == "stretch":
                        self.assertEqual((w, h), (640, 640))
                    else:
                        self.assertLessEqual(
                            abs(min(w, h) - 640 * min(size) / max(size)), 0.5
                        )
                    proposals = np.array(
                        [
                            [w / 4, h / 8, w, h, 11, 0.9, 0.8],
                            [0, 0, w / 2, h / 4, 4, 0.7, 0.6],
                        ],
                        np.float32,
                    )
                    with patch.object(
                        self.exp.decode, "proposals", return_value=proposals
                    ) as forward:
                        d = self.exp.propose(self.adapter, image, mode)
                    self.assertEqual(forward.call_count, 1)
                    self.assertEqual(forward.call_args.args[1].size, (w, h))
                    expected = {"limit": 800}
                    if mode == "compact":
                        expected["halo"] = 0
                    self.assertEqual(forward.call_args.kwargs, expected)
                    x, y = size
                    np.testing.assert_array_equal(
                        d,
                        np.array(
                            [
                                [x / 4, y / 8, x, y, 11, 0.9, 0.8],
                                [0, 0, x / 2, y / 4, 4, 0.7, 0.6],
                            ],
                            np.float32,
                        ),
                    )

    def test_label_ids_and_empty_predictions(self):
        ids = [1, 90]
        d = np.array([[10, 4, 110, 30, 1, 0.5, 0.5]], np.float32)
        rows = self.exp.decode_frame(d, (110, 30), self.recipe, 123, ids)
        self.assertEqual(
            rows,
            [
                {
                    "image_id": 123,
                    "category_id": 90,
                    "score": 0.25,
                    "bbox": [10, 4, 100, 26],
                }
            ],
        )
        self.assertEqual(
            self.exp.decode_frame(d[:0], (110, 30), self.recipe, 123, ids), []
        )

    def test_native_cache_requires_matching_parent_and_recipe(self):
        base = {
            "checkpoint_sha256": "hash",
            "device": "cpu",
            "recipe": self.recipe,
            "images": [],
        }
        for change in (
            {"resize": "letterbox"},
            {"recipe": dict(self.recipe, iou=0.51)},
            {"device": "cuda"},
            {"checkpoint_sha256": "another"},
        ):
            with (
                patch.object(
                    self.exp, "read_cache", return_value=(base | change, [], {})
                ),
                self.assertRaises(ValueError),
            ):
                self.exp.native_cache(None, None, self.adapter)
        with patch.object(self.exp, "read_cache", return_value=(base, [], {})):
            self.assertEqual(self.exp.native_cache(None, None, self.adapter), ([], []))

    def test_reject_invalid_geometry_or_mode(self):
        for size, mode in (((0, 1), "stretch"), ((3, 5), "unknown")):
            with self.assertRaises(ValueError):
                self.exp.dimensions(size, mode)

    @unittest.skipUnless(find_spec("pycocotools"), "Requires COCO evaluator")
    def test_support_measures_coverage_without_unique_matching(self):
        labels = [
            {"bbox": [1, 2, 8, 4], "area": 27, "category_id": cls}
            for cls in (90, 90, 5)
        ]
        rows = np.array([[1, 2, 9, 6, 1, 0.5, 0.75]], np.float32)
        ids = np.array([5, 90])
        self.assertEqual(
            list(self.exp.support_rows(rows, labels, ids)),
            [(27, 1, 1), (27, 1, 1), (27, 0, 1)],
        )
        self.assertEqual(
            list(self.exp.support_rows(rows[:0], labels, ids)), [(27, 0, 0)] * 3
        )
        self.assertEqual(list(self.exp.support_rows(rows, [], ids)), [])

    def test_letterbox_reuses_only_identical_frame_geometry(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (root / "annotations").mkdir()
        (root / "val2017").mkdir()
        labels = root / "annotations/instances_val2017.json"
        labels.write_text(json.dumps({"categories": [{"id": 1, "name": "person"}]}))
        checkpoint = root / "model.pt"
        checkpoint.write_bytes(b"fixture")
        (root / "val2017/manifest.json").write_text("{}")
        Image.new("RGB", (192, 256)).save(root / "val2017/000000000002.jpg")
        images = [
            {"id": 1, "width": 640, "height": 384},
            {"id": 2, "width": 192, "height": 256},
        ]
        adapter = SimpleNamespace(
            recipe=self.recipe,
            weights_sha256=self.exp.digest(checkpoint),
            categories=[SimpleNamespace(category_id=1, name="person")],
            net=SimpleNamespace(parameters=list),
            person=False,
            device="cpu",
        )
        args = SimpleNamespace(
            root=root,
            native_cache=root,
            mode="letterbox",
            output=root / "results",
            device="cpu",
            checkpoint=checkpoint,
        )
        records = [[1, 640, 384, 1], [2, 192, 256, 1]]
        old = np.zeros((2, 1, 7), np.float32)
        old[:, 0] = [1, 2, 10, 20, 0, 0.25, 0.75]
        scaled = np.array([[10, 20, 480, 640, 0, 0.5, 0.75]], np.float32)
        with (
            patch.object(self.exp, "VAL_SHA", self.exp.digest(labels)),
            patch.object(self.exp, "select", return_value=images),
            patch.object(self.exp, "native_cache", return_value=(records, old)),
            patch.object(
                self.exp, "load_model", return_value=SimpleNamespace(adapter=adapter)
            ),
            patch.object(self.exp.decode, "proposals", return_value=scaled) as forward,
        ):
            self.exp.collect(args)
        self.assertEqual(forward.call_count, 1)
        self.assertEqual(forward.call_args.args[1].size, (480, 640))
        path = args.output / "cache/val2017"
        report = json.loads((path / "manifest.json").read_bytes())
        self.assertEqual(report["reused"], 1)
        self.assertEqual(report["images"], records)
        self.assertEqual(report["resize"], "letterbox")
        self.assertEqual(
            report["proposals_sha256"], self.exp.digest(path / "proposals.npy")
        )
        raw = np.load(path / "proposals.npy", allow_pickle=False)
        np.testing.assert_array_equal(raw[0, 0], old[0, 0])
        np.testing.assert_array_equal(raw[1, 0], [4, 8, 192, 256, 0, 0.5, 0.75])
