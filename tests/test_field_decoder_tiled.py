"""Verify the coverage and coordinate contract of overview plus detail inference."""

import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from volokitin_vision.detectors import Category, Detection


class Fixture:
    parent = SimpleNamespace(
        device="cpu",
        categories=(Category(1, "person", 0), Category(13, "stop sign", 1)),
    )
    params = 123
    kind = "context"
    mode = "scores"

    def __init__(self, rows):
        self.rows = iter(rows)
        self.seen = []

    def predict_frame(self, image, threshold):
        self.seen.append((image.size, threshold))
        return np.asarray(next(self.rows), np.float32).reshape(-1, 6)

    def synchronize(self):
        pass


@unittest.skipUnless(
    find_spec("torch") and find_spec("torchvision"), "Requires Field dependencies"
)
class OverviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from benchmarks import field_decoder_tiled

        cls.tiled = field_decoder_tiled

    def test_exact_grid_and_no_duplicate_global_view(self):
        for size, count in [
            ((320, 220), 0),
            ((640, 640), 0),
            ((641, 1), 2),
            ((3840, 2160), 50),
            ((7680, 4320), 220),
        ]:
            windows = self.tiled.Views()(SimpleNamespace(size=size))
            self.assertEqual(len(windows), count + 1)
            self.assertEqual(windows[0], (0, 0, *size))
            self.assertEqual(len(set(windows)), len(windows))
            self.assertEqual(windows[-1][2:], size)
        model = Fixture([[[0, 0, 320, 100, 0, 0.9]]])
        result = self.tiled.predict(model, Image.new("RGB", (320, 220)))
        self.assertEqual(len(result.detections), 1)
        self.assertEqual(len(model.seen), 1)
        self.assertEqual(result.stats["tiles"], 0)

    def test_magnified_windows_and_limits(self):
        for size in (0, 448.0, -448, 320, 1024):
            with self.assertRaises(ValueError):
                self.tiled.Views(size)
        planner = self.tiled.Views(448)
        self.assertEqual((planner.overlap, planner.max_side), (192, 184))
        for size, count in [((3840, 2160), 121), ((7680, 4320), 511)]:
            plan = planner(SimpleNamespace(size=size))
            self.assertEqual(len(plan), count)
            self.assertEqual(plan[-1][2:], size)
            self.assertTrue(
                all(r - l == 448 and b - t == 448 for l, t, r, b in plan[1:])
            )
        result = self.tiled.predict(
            Fixture([[], [], [], []]), Image.new("RGB", (960, 448)), detail_size=448
        )
        self.assertEqual(result.stats["detail_size"], 448)
        self.assertEqual(result.stats["max_detail_side"], 184)
        self.assertEqual(result.stats["tiles"], 3)

    def test_edge_margins_and_guaranteed_detail_coverage(self):
        t = self.tiled
        bounds = (0, 0, 1567, 640)
        tiles = t.Views()(SimpleNamespace(size=bounds[2:]))[1:]

        def accepted(left, right, tile):
            d = Detection(1, "person", 0.5, (left, 0, right, 30), 1, tile)
            return t.detail_box(d, bounds)

        self.assertTrue(accepted(0, 248, tiles[0]))
        self.assertFalse(accepted(0, 249, tiles[0]))
        self.assertTrue(accepted(600, 636, tiles[0]))
        self.assertFalse(accepted(600, 637, tiles[0]))
        self.assertFalse(accepted(386, 418, tiles[1]))
        self.assertTrue(accepted(388, 418, tiles[1]))
        self.assertTrue(accepted(1537, 1567, tiles[-1]))
        for left in range(bounds[2] - t.MAX_SIDE + 1):
            right = left + t.MAX_SIDE
            self.assertTrue(
                any(
                    tile[0] <= left and right <= tile[2] and accepted(left, right, tile)
                    for tile in tiles
                )
            )

    def test_project_once_keep_overview_and_suppress_same_class_duplicates(self):
        model = Fixture(
            [
                [[10, 10, 450, 470, 0, 0.9], [405, 20, 430, 50, 0, 0.5]],
                [
                    [0, 10, 300, 180, 0, 0.99],  # too large for a local detail
                    [600, 6, 639, 51, 0, 0.95],  # clipped internal edge
                    [405, 20, 430, 50, 0, 0.7],
                ],
                [
                    [21, 20, 46, 50, 0, 0.8],
                    [21, 20, 46, 50, 1, 0.7],
                    [520, 20, 640, 100, 0, 0.6],  # true frame boundary
                    [380, 40, 390, 50, 1, 0.25],  # exclusive threshold
                ],
            ]
        )
        result = self.tiled.predict(model, Image.new("RGB", (1024, 640)))
        self.assertEqual(
            model.seen, [((1024, 640), 0.25), ((640, 640), 0.25), ((640, 640), 0.25)]
        )
        self.assertEqual(result.stats["eligible_local"], 4)
        self.assertEqual(result.stats["selected_local"], 3)
        self.assertEqual(
            [(d.xyxy, d.category_id, d.tile_id) for d in result.detections],
            [
                ((10, 10, 450, 470), 1, 0),
                ((405, 20, 430, 50), 1, 2),
                ((405, 20, 430, 50), 13, 2),
                ((904, 20, 1024, 100), 1, 2),
            ],
        )

    def test_can_return_local_people_with_empty_overview(self):
        model = Fixture([[], [], [[12, 42, 33, 99, 0, 0.8], [2, 5, 6, 8, 1, 0.9]]])
        result = self.tiled.predict(
            model, Image.new("RGB", (1024, 640)), classes=["person"]
        )
        self.assertEqual(result.stats["overview_candidates"], 0)
        self.assertEqual(len(result.detections), 1)
        self.assertEqual(result.detections[0].xyxy, (396, 42, 417, 99))

    def test_batch_size_limits_and_single_view_fallback(self):
        image = Image.new("RGB", (410, 320))
        model = Fixture([[]])
        for value in (0, 9, True, 2.5):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.tiled.predict(model, image, batch_size=value)
        result = self.tiled.predict(model, image, batch_size=8)
        self.assertEqual(model.seen, [((410, 320), 0.25)])
        self.assertEqual(result.stats["batch_sizes"], [1])

    def test_batch_with_overview_and_local_windows_in_original_coordinates(self):
        t = self.tiled
        image = Image.new("RGB", (1024, 640))
        model = Fixture([])
        model.mode = "joint"

        def features(parent, sizes, frames):
            self.assertIs(parent, model.parent)
            self.assertEqual(sizes, [image.size, (640, 640), (640, 640)])
            self.assertEqual(
                [x[0] for x in frames], [(640, 400), (640, 640), (640, 640)]
            )
            self.assertTrue(all(x[1].shape == (640, 640, 3) for x in frames))
            rows = np.array(
                [
                    [[700, 30, 980, 380, 0, 1]],
                    [[105, 50, 140, 80, 0, 1]],
                    [[26, 30, 46, 70, 0, 1]],
                ],
                np.float32,
            )
            return rows, np.zeros((3, 1, 5), np.float16)

        def head(rows, visual):
            self.assertEqual(visual.dtype, t.torch.float32)
            self.assertTrue(t.torch.is_inference_mode_enabled())
            z = rows.new_tensor([[2.0], [0.0], [1.0]])
            delta = rows.new_zeros((3, 1, 4))
            delta[0, 0, 2] = 0.25
            return z, delta

        model.head = head
        with patch.object(t.data, "extract", side_effect=features) as extract:
            result = t.predict(model, image, score=0.5, batch_size=8)
        extract.assert_called_once()
        self.assertEqual(result.stats["batch_sizes"], [3])
        self.assertEqual(result.stats["calls"], 1)
        self.assertEqual(len(result.stats["windows"]), 3)
        self.assertEqual(
            [(d.xyxy, d.tile_id) for d in result.detections],
            [((700, 30, 1024, 380), 0), ((410, 30, 430, 70), 2)],
        )

    def test_singleton_tail_uses_same_model_and_keeps_view_count(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        image, checkpoint, output = root / "in.png", root / "model.zip", root / "out"
        Image.new("RGB", (1024, 640)).save(image)
        checkpoint.write_bytes(b"fixture")
        model = Fixture([[[12, 42, 33, 99, 0, 0.8]]])
        t = self.tiled
        model.head = lambda rows, visual: (rows[:, :, 5], rows[:, :, :4])
        inputs = (np.zeros((2, 1, 6), np.float32), np.zeros((2, 1, 1), np.float16))
        with (
            patch.object(t.bundle, "load", return_value=model),
            patch.object(t.data, "extract", return_value=inputs) as extract,
        ):
            summary = t.run(checkpoint, image, output, "cpu", batch_size=2)
        extract.assert_called_once()
        self.assertEqual(model.seen, [((640, 640), 0.25)])
        self.assertEqual(summary["views"], 3)
        self.assertEqual(summary["batch_size"], 2)
        self.assertEqual(summary["calls"], 2)
        self.assertEqual(summary["people"], 1)

    def test_output_is_new_and_in_source_pixels(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        image, checkpoint, output = root / "in.png", root / "model.zip", root / "out"
        Image.new("RGB", (640, 1024)).save(image)
        checkpoint.write_bytes(b"fixture")
        model = Fixture([[], [], [[10, 540, 30, 610, 0, 0.9]]])
        with patch.object(self.tiled.bundle, "load", return_value=model) as load:
            summary = self.tiled.run(checkpoint, image, output, "cpu")
            with self.assertRaises(FileExistsError):
                self.tiled.run(checkpoint, image, output, "cpu")
            load.assert_called_once()
        self.assertEqual(summary["views"], 3)
        self.assertEqual(summary["people"], 1)
        self.assertGreater(summary["rgb_to_boxes_ms"], 0)
        self.assertEqual(json.loads((output / "summary.json").read_bytes()), summary)
        detections = json.loads((output / "predictions.json").read_bytes())[
            "detections"
        ]
        self.assertEqual(detections[0]["xyxy"], [10, 924, 30, 994])
        with Image.open(output / "overlay.jpg") as overlay:
            self.assertEqual(overlay.size, (640, 1024))
