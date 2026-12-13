import unittest
from types import SimpleNamespace
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from PIL import Image

from vv import compare, selector


class SelectorTests(unittest.TestCase):
    def test_reserved_frames(self):
        data = {"source_sha256": "abc", "sources": [
            dict(id=i, scene=str(i), split="valid" if i == 10 else "train") for i in [3, 10, 12, 14]]}
        meta = dict(ids=[3, 14], scenes=["14", "3"], source_sha256="abc", gap=2)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "selector.json"
            path.write_text(json.dumps(meta))
            self.assertEqual([s["id"] for s in compare.evaluation_rows(data, "valid")], [10])
            self.assertEqual([s["id"] for s in compare.evaluation_rows(data, "buffer", path.parent)], [12])
            path.write_text(json.dumps(dict(meta, ids=[3])))
            with self.assertRaises(ValueError):
                compare.evaluation_rows(data, "buffer", path.parent)

    def test_assignments_keep_pred_order_and_exclude_duplicates(self):
        boxes = [[5, 0, 10, 10], [50, 5, 20, 15]]
        preds = np.array([[50, 5, 70, 20, .9], [50, 5, 70, 20, .8],
                          [5, 0, 15, 10, .7], [5, 0, 15, 10, .5]])
        self.assertEqual(compare.assignments(preds, boxes).tolist(), [1, -1, 0, -1])
        self.assertEqual(compare.assignments(preds, []).tolist(), [-1] * 4)
        self.assertEqual(compare.assignments([], boxes).tolist(), [])

    def test_buffer_rejects_detector_fine_tuning(self):
        from unittest.mock import patch
        from contextlib import redirect_stderr
        from io import StringIO
        args = ["compare", "--run", "buffer", "--device", "cpu", "--subset", "buffer",
                "--selector", "model", "--checkpoint", str(Path(__file__).resolve())]
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "prepared" / "pilot"
            folder.mkdir(parents=True)
            (folder / "manifest.json").write_text("{}")
            with patch.object(compare, "DATA", Path(tmp)), patch("sys.argv", args), redirect_stderr(StringIO()) as log:
                with self.assertRaises(SystemExit):
                    compare.main()
                self.assertIn("COCO", log.getvalue())

    def test_gap_and_disjoint_sources(self):
        rows = [dict(id=i, scene=str(i), split="valid" if i == 10 else "train") for i in [3, 10, 12, 14]]
        self.assertEqual([s["id"] for s in selector.training_rows(rows, 2)], [3, 14])
        with self.assertRaises(ValueError):
            selector.training_rows(rows, 7)
        rows[0]["scene"] = "10"
        with self.assertRaises(ValueError):
            selector.training_rows(rows)

    def test_labels_and_thumbnail(self):
        s = dict(width=3840, height=2160, boxes=[[0, 0, 1, 1], [3838, 2158, 2, 2]])
        y = selector.labels(s)
        self.assertEqual(y.sum(), 2)
        self.assertEqual((y[0, 0, 0], y[0, -1, -1]), (1, 1))
        x = selector.thumbnail(Image.new("RGB", (192, 108)))
        self.assertEqual(x.shape, (3, 544, 960))

    def test_unique_and_marginal_gain(self):
        grid = [(0, 0), (50, 0), (180, 0)]
        heat = np.zeros((10, 28), np.float32)
        heat[5, 6], heat[5, 23] = 2., .9
        self.assertEqual(selector.rank_windows(heat, grid, 100, 280, 100, 2), [grid[0], grid[2]])
        self.assertEqual(selector.rank_windows(heat*0, grid, 100, 280, 100, 3), grid)
        with self.assertRaises(ValueError):
            selector.rank_windows(heat, grid, 100, 280, 100, 4)
        with self.assertRaises(ValueError):
            selector.rank_windows(heat, grid*2, 100, 280, 100, 2)

    def test_runs_only_chosen_windows(self):
        visits = []
        def predict(image, threshold):
            visits.append(image.size)
            return SimpleNamespace(data={"class_name": ["car", "bus"]}, confidence=np.array([.88, .8]),
                                   xyxy=np.array([[8, 10, 40, 30], [48, 25, 66, 75]]))
        im = Image.new("RGB", (300, 100))
        preds, count = compare.predict(SimpleNamespace(predict=predict), im, 3, .25, 100, 100,
                                       origins=[(200, 0)])
        self.assertEqual(count, 1)
        self.assertEqual(visits, [(100, 100)])
        np.testing.assert_array_equal(preds[0, :4], [208, 10, 240, 30])
        with self.assertRaises(ValueError):
            compare.predict(None, im, 3, .25, 100, 100, origins=[])

    def test_pooled_statistics(self):
        rows = [dict(gt=1, mode=dict(tp=1, xyxy_score=[0, 0], seconds=1, covered=1)),
                dict(gt=4, mode=dict(tp=2, xyxy_score=[0, 0], seconds=2, covered=3))]
        self.assertEqual(compare.summary(rows, ["mode"])["mode"], dict(
            tp=3, fp=1, fn=2, precision=.75, recall=.6, mean_seconds=1.5, covered=4))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch optional for data-only tests")
    def test_real_network_shape(self):
        import torch
        torch.manual_seed(42)
        net = selector.network().eval()
        out = selector.heatmap(net, Image.new("RGB", (192, 108)))
        self.assertEqual(out.shape, (selector.H, selector.W))
        self.assertTrue(np.all((out >= 0) & (out <= 1)))
        portrait = selector.heatmap(net, Image.new("RGB", (108, 192)))
        self.assertEqual(portrait.shape, (selector.W, selector.H))
