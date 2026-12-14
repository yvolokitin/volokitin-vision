"""Synthetic COCO person transfer checks. No external weights, network or MPS."""
from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image


@unittest.skipUnless(find_spec("torch") and find_spec("torchvision"), "Install the train extra")
class TransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from benchmarks import coco26
        cls.c, cls.torch = coco26, torch
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        cls.torch.set_num_threads(cls.threads)

    def test_one_call_five_views_and_only_person(self):
        calls = []

        def raw(crops):
            calls.append([c.size for c in crops])
            for _ in crops:
                ids = np.full(300, 79)
                ids[:3] = [0, 0, 1]
                boxes = np.tile([0, 0, 4, 3], (300, 1))
                boxes[1] = [2, 0, 2, 3]
                scores = np.ones(300)
                scores[0] = .25
                yield ids, boxes, scores

        rows = self.c.propose(Image.new("RGB", (33, 17)), SimpleNamespace(raw=raw))
        self.assertEqual(calls, [[(33, 17)] + [(19, 10)]*4])
        self.assertEqual(rows.shape, (5, 7))
        np.testing.assert_array_equal(rows[:, :2], [[0, 0], [0, 0], [14, 0], [0, 7], [14, 7]])
        np.testing.assert_array_equal(rows[:, 4:], [[.25, 0, i] for i in range(5)])

    def test_empty_invalid_and_capped(self):
        model = self.c.votes22.VoteNet(False).eval()
        empty = self.c.resolve(np.empty((0, 7)), (100, 200), {"single-42": model})
        for rows in empty.values():
            self.assertEqual(rows.shape, (0, 7))
        for bad in ([0, 0, 2, 3, 1, 1, 0], [0, 0, 2, 3, np.nan, 0, 0], [0, 0, 2, 3, .1, 0, 5]):
            with self.assertRaises(ValueError):
                self.c.resolve(np.array([bad]), (10, 10), {})
        rows = np.array([[i, 1, i+1, 2, i/200, 0, 0] for i in range(101)])
        for boxes in self.c.resolve(rows, (102, 3), {}).values():
            self.assertLessEqual(len(boxes), 100)
            self.assertTrue((np.diff(boxes[:, 4]) <= 0).all())
        self.assertEqual(len(self.c.resolve(rows, (102, 3), {})["whole"]), 100)

    def test_frozen_whole_and_cross_view_control(self):
        rows = np.array([[0, 0, 10, 10, .9, 0, 0], [1, 0, 11, 10, .6, 0, 1],
                         [10, 10, 20, 20, .005, 0, 0]])
        out = self.c.resolve(rows, (80, 90), {})
        np.testing.assert_array_equal(out["whole"], rows[[0, 2]])
        np.testing.assert_array_equal(out["nms"], rows[:1])
        np.testing.assert_allclose(out["weighted"][0, :4], [.4, 0, 10.4, 10], atol=1e-6)
        self.assertEqual(self.c.detections(4, rows[1:2]), [
            {"image_id": 4, "category_id": 1, "score": .6, "bbox": [1., 0., 10., 10.]}])

    def test_gate_requires_both_metrics_against_each_control(self):
        table = {k: {"ap": 50., "ap_small": 10.} for k in self.c.METHODS}
        table["cross-42"] = {"ap": 51., "ap_small": 12.}
        self.assertEqual(self.c.decision(table), {"transfer": True, "practical": True})
        table["whole"]["ap"] = 52.
        self.assertEqual(self.c.decision(table), {"transfer": True, "practical": False})
        table["weighted"]["ap_small"] = 12.
        self.assertEqual(self.c.decision(table), {"transfer": False, "practical": False})

    @unittest.skipUnless(find_spec("pycocotools"), "Install pycocotools for the independent scoring check")
    def test_official_eval_includes_empty_frames_and_crowds(self):
        categories = [{"id": 1, "name": "person"}, {"id": 2, "name": "bicycle"}]
        labels = [dict(id=i, image_id=i, bbox=[3, 4, 5, 6], category_id=1 if i != 3 else 2,
                       iscrowd=int(i == 2), area=30) for i in (1, 2, 3)]
        gt = dict(images=[{"id": i} for i in (1, 2, 3, 4)], categories=categories, annotations=labels)
        with tempfile.TemporaryDirectory() as tmp:
            src, path = Path(tmp)/"gt.json", Path(tmp)/"dt.jsonl"
            src.write_text(json.dumps(gt))

            def test(scores):
                records = []
                for i, confidence in enumerate(scores, 1):
                    box = dict(image_id=i, category_id=1, score=confidence, bbox=[3, 4, 5, 6])
                    records.append(dict(image_id=i, detections=[box] if confidence else []))
                path.write_text("".join(json.dumps(r)+"\n" for r in records))
                return self.c.score(src, path)
            a = test([.6, .9, 0, .7])
            self.assertEqual(a["frames"], 4)
            self.assertAlmostEqual(a["ap"], 50.)
            self.assertAlmostEqual(a["ap_small"], 50.)
            self.assertAlmostEqual(test([0, 0, 0, 0])["ap"], 0.)
            with self.assertRaises(ValueError):
                test([.6, .9, .8])
