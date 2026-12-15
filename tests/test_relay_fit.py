"""Small CPU fixtures for the cache-only Relay training protocol."""

import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np


@unittest.skipUnless(
    find_spec("torch") and find_spec("torchvision"), "Requires field extra"
)
class RelayFitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        from benchmarks import relay_fit

        cls.t = torch
        cls.f = relay_fit
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        cls.t.set_num_threads(cls.threads)

    def setUp(self):
        t = self.t
        self.ids = [7, 11]
        self.data = {
            "images": [{"id": i, "width": 100, "height": 100} for i in self.ids],
            "annotations": [
                {"image_id": 7, "category_id": 1, "bbox": [25, 25, 50, 50]}
            ],
        }
        x = t.randn(2, 300, 736, generator=t.Generator().manual_seed(7))
        x[..., 324:328] = x[..., -84:-80] = t.tensor([0.1, 0.1, 0.1, 0.1])
        x[0, 0, -84:-80] = t.tensor([0.5, 0.5, 0.5, 0.5])
        x[..., -80:] = -5
        x[..., -80] = 20 - t.arange(300) / 20
        self.x = x
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def cache(self):
        self.enterContext(patch.object(self.f, "IMAGES", len(self.ids)))
        np.save(self.folder / "states.npy", self.x.numpy())
        index = {
            "part": "train",
            "origin": "a" * 64,
            "ids": self.ids,
            "batch": 6,
            "sha": self.f.sha(self.folder / "states.npy"),
        }
        (self.folder / "index.json").write_text(json.dumps(index))
        return index

    def test_exact_seed_and_legacy_sampling(self):
        t = self.t
        scores = self.x[..., -80:].amax(-1)
        order = scores.argsort(-1, descending=True)
        rng = t.Generator().manual_seed(1512)
        offsets = t.rand(2, 236, generator=rng).argsort(-1)[:, :16]
        expected = t.cat([order[:, :64], order[:, 64:].gather(1, offsets)], -1)
        rows, y = self.f.prepare(self.data, self.ids, self.x, "sampled")
        for i in range(2):
            self.assertEqual(len(expected[i].unique()), 80)
            self.assertTrue(t.equal(rows[i], self.x[i, expected[i]]))
        self.assertTrue(t.equal(y, self.f.targets(self.data, self.ids, rows)))
        self.assertTrue(t.equal(self.f.inputs(rows, 3)[0], rows[..., :192]))
        self.assertTrue(t.equal(self.f.inputs(rows, 4)[0], rows[..., 328:520]))
        self.assertFalse(y[1].any())

    def test_discarded_winner_still_owns_gt_for_full_assignment(self):
        t = self.t
        # A stronger match for class 0 lies outside the sampled query set.
        # The competing class 1 controls the sampling order in this image.
        self.x[0, :, -79] = self.x[0, :, -80]
        self.x[0, :, -80] = 0.0
        kept = self.f._indices(self.x, t.Generator().manual_seed(1512))
        omitted = next(k for k in range(64, 300) if k not in kept[0])
        self.x[0, omitted, -84:-80] = self.x[0, 0, -84:-80]
        self.x[0, omitted, -80] = 2.0
        rows, full = self.f.prepare(self.data, self.ids, self.x)
        old, sampled = self.f.prepare(self.data, self.ids, self.x, "sampled")
        self.assertTrue(t.equal(rows, old))
        self.assertEqual(float(sampled[0, 0, 0]), 1.0)
        self.assertEqual(float(full[0, 0, 0]), 0.0)
        expected = self.f.targets(self.data, self.ids, self.x)
        self.assertTrue(t.equal(full, self.f._gather(expected, kept)))

    def test_reject_modified_cache_wrong_split_and_nonfinite_tail(self):
        index = self.cache()
        for changes in ({"sha": "0" * 64}, {"part": "dev"}, {"ids": [7, 7]}):
            (self.folder / "index.json").write_text(json.dumps({**index, **changes}))
            with self.assertRaisesRegex(ValueError, "training cache"):
                self.f._cache(self.folder)
        self.x[1, 299, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            self.f.prepare(self.data, self.ids, self.x, "sampled")

    def test_wrong_id_order_or_mode_fails_before_fit(self):
        self.cache()
        dest = self.folder / "out"
        with (
            patch.object(self.f, "training_data", return_value=self.data),
            patch.object(self.f, "sample", return_value=self.ids[::-1]),
            self.assertRaisesRegex(ValueError, "image order"),
        ):
            self.f.fit(self.folder, self.folder, 4, dest)
        with self.assertRaises(ValueError):
            self.f.fit(self.folder, self.folder, 4, dest, assignment="random")
        self.assertFalse(dest.exists())

    def test_single_cpu_update_reload_and_hashes(self):
        index = self.cache()
        self.enterContext(patch.object(self.f, "training_data", return_value=self.data))
        self.enterContext(patch.object(self.f, "sample", return_value=self.ids))
        self.enterContext(patch.object(self.f, "EPOCHS", 1))
        for depth, assignment in [(3, "full"), (4, "sampled")]:
            out = self.folder / assignment
            result = self.f.fit(
                self.folder, self.folder, depth, out, assignment=assignment
            )
            path = out / "head.pt"
            saved = self.t.load(path, weights_only=True, map_location="cpu")
            model = self.f.RelayHead()
            model.load_state_dict(saved.pop("state"), strict=True)
            self.assertTrue(all(self.t.isfinite(p).all() for p in model.parameters()))
            self.assertEqual(result, {**saved, "sha": self.f.sha(path)})
            self.assertEqual(result, json.loads((out / "fit.json").read_bytes()))
            self.assertEqual(saved["cache_sha256"], index["sha"])
            self.assertEqual(saved["assignment"], assignment)
            self.assertEqual(saved["seed"], 5133)
            self.assertEqual(saved["depth"], depth)
            self.assertEqual(saved["trainable"], 119525)
            self.assertEqual(len(saved["loss"]), 1)
            with self.assertRaises(FileExistsError):
                self.f.fit(self.folder, self.folder, depth, out)
