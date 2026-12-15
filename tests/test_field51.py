"""Contracts for VV Field reranking, caching and checkpoint transfer."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np


@unittest.skipUnless(
    find_spec("torch") and find_spec("torchvision"), "Requires field extra"
)
class Field51Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        from benchmarks import field51, field51_cache

        cls.torch, cls.exp, cls.cache = torch, field51, field51_cache
        cls.addClassCleanup(torch.set_rng_state, torch.get_rng_state())
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cls.recipe = {
            "quality": 1.0,
            "iou": 0.52,
            "vote": 0.6,
            "power": 3.0,
            "views": [[1.0, 0]],
        }

    def test_select_is_reproducible_and_excludes_demonstrations(self):
        data = {"images": [{"id": k} for k in range(500)]}
        seen = self.cache.select(data, "train2017", 240)
        self.assertFalse(self.cache.DEMO_IDS.intersection(r["id"] for r in seen))
        data["images"].reverse()
        self.assertEqual(self.cache.select(data, "train2017", 240), seen)
        for split, n in [("train2017", 501), ("val2017", 240), ("test2017", 240)]:
            with self.assertRaises(ValueError):
                self.cache.select(data, split, n)

    def test_replay_matches_live_parent_and_class_ids(self):
        raw = np.array(
            [
                [1, 1, 10, 10, 0, 0.9, 0.8],
                [2, 1, 10, 10, 0, 0.6, 0.9],
                [1, 1, 10, 10, 1, 0.3, 0.7],
            ],
            np.float32,
        )
        d, x = self.exp.prepare(raw, (12, 12), self.recipe)
        np.testing.assert_array_equal(
            d, self.exp.decode.combine([raw], (12, 12), self.recipe)
        )
        self.assertEqual(x.shape, (2, self.exp.WIDTH))
        result = self.exp.coco_rows(17, d, [1, 90])
        self.assertEqual([r["category_id"] for r in result], [1, 90])
        self.assertEqual(result[0]["bbox"][2], float(d[0, 2]) - float(d[0, 0]))
        empty, _ = self.exp.prepare(raw[:0], (12, 12), self.recipe)
        self.assertEqual(empty.shape, (0, 6))

    def test_head_trains_and_reloads_only_for_its_parent(self):
        torch = self.torch
        torch.manual_seed(7)
        x = torch.randn(96, self.exp.WIDTH)
        classes = torch.arange(96) % 2
        scores = torch.full((96,), 0.5)
        with redirect_stdout(io.StringIO()):
            model, losses = self.exp.optimize(
                (x, classes, scores, (x[:, 0] > 0).float()), epochs=12
            )
        self.assertLess(losses[-1], losses[0])
        with tempfile.TemporaryDirectory() as work:
            p = Path(work) / "test.pt"
            torch.save(
                {
                    "format": self.exp.FORMAT,
                    "parent_sha256": "hash",
                    "recipe": self.recipe,
                    "state": model.state_dict(),
                },
                p,
            )
            with self.assertRaises(ValueError):
                self.exp.restore(p, "different", self.recipe)
            with self.assertRaises(ValueError):
                self.exp.restore(p, "hash", dict(self.recipe, vote=0.5))
            restored = self.exp.restore(p, "hash", self.recipe)
            d = np.column_stack(
                [
                    np.arange(96),
                    np.zeros(96),
                    np.arange(96) + 1,
                    np.ones(96),
                    classes.numpy(),
                    scores.numpy(),
                ]
            ).astype(np.float32)
            ordered = self.exp.rerank(restored, d, x.numpy())
            np.testing.assert_array_equal(ordered, self.exp.rerank(model, d, x.numpy()))
            np.testing.assert_array_equal(
                ordered[ordered[:, 0].argsort(), :5], d[:, :5]
            )
            self.assertTrue(np.all(ordered[:-1, 5] >= ordered[1:, 5]))

    def test_cache_verifies_hash_and_image_alignment(self):
        exp = self.exp
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            (root / "annotations").mkdir()
            folder = root / "train2017"
            folder.mkdir()
            labels = root / "annotations/instances_train2017.json"
            cats = [[i, str(i)] for i in range(80)]
            labels.write_text(
                json.dumps(
                    {
                        "images": [{"id": 11111, "width": 10, "height": 10}],
                        "categories": [{"id": k, "name": n} for k, n in cats],
                    }
                )
            )
            raw = folder / "proposals.npy"
            np.save(raw, np.zeros((1, 800, 7), dtype=np.float32))
            record = {
                "images": [[11111, 10, 10, 0]],
                "categories": cats,
                "seed": exp.SEED,
                "recipe": self.recipe,
                "labels_sha256": exp.digest(labels),
                "split": "train2017",
                "proposals_sha256": exp.digest(raw),
            }
            path = folder / "manifest.json"
            path.write_text(json.dumps(record))
            with patch.object(exp, "TRAIN_SHA", exp.digest(labels)):
                exp.read_cache(root, root, "train2017")
                path.write_text(json.dumps(dict(record, images=[[11111, 30, 10, 0]])))
                with self.assertRaisesRegex(ValueError, "Wrong image"):
                    exp.read_cache(root, root, "train2017")
                path.write_text(json.dumps(record))
                raw.write_bytes(b"bad")
                with self.assertRaisesRegex(ValueError, "Changed proposals"):
                    exp.read_cache(root, root, "train2017")
