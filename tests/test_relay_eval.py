"""Refuse incomplete, mismatched and stale single-pass results."""

import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch


@unittest.skipUnless(
    find_spec("torch") and find_spec("torchvision"), "Install Field dependencies"
)
class RelayEvalTests(unittest.TestCase):
    def setUp(self):
        from benchmarks import relay_eval as ev

        self.ev = ev
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(ev, "labels", return_value=object()))
        self.data = {
            "frames": 5000,
            "forward_images": 5000,
            "labels_sha256": ev.VAL_SHA,
            "category": "COCO-80",
            "maxDets": 100,
            "recipe": {"views": 1},
            "name": "R3",
            "predictions_sha256": "a" * 64,
        }
        self.meta = self.tmp / "stream.json"

    def test_denies_multi_pass_and_other_protocols(self):
        for key, value in (
            ("forward_images", 5001),
            ("frames", 4999),
            ("labels_sha256", "x"),
            ("category", "person"),
            ("maxDets", 300),
            ("recipe", {"views": 2}),
        ):
            with self.subTest(key=key):
                self.meta.write_text(json.dumps({**self.data, key: value}))
                with self.assertRaisesRegex(ValueError, "Unexpected protocol"):
                    self.ev.rescore(self.tmp, self.tmp)

    def test_denies_missing_ranks(self):
        self.meta.write_text(json.dumps(self.data))
        with (
            patch.object(self.ev, "predictions", return_value=[]),
            self.assertRaisesRegex(ValueError, "Incomplete ranking"),
        ):
            self.ev.rescore(self.tmp, self.tmp)

    def test_does_not_replace_changed_report(self):
        self.meta.write_text(json.dumps(self.data))

        def fake_score(gt, rows, category, *, breakdown):
            self.assertIsNone(category)
            breakdown.extend(range(80))
            return {"AP": 22}

        path = self.tmp / "report.json"
        path.write_text("{}")
        with (
            patch.object(self.ev, "predictions", return_value=range(500000)),
            patch.object(self.ev, "score", fake_score),
            self.assertRaisesRegex(ValueError, "disagrees"),
        ):
            self.ev.rescore(self.tmp, self.tmp)
        self.assertEqual(path.read_text(), "{}")

    def test_invalid_depth_or_batch(self):
        for name, batch in (("R2", 1), ("R4", 0), ("R3", 33)):
            with self.assertRaisesRegex(ValueError, "Invalid variant"):
                self.ev.evaluate(None, self.tmp, self.tmp, name, batch=batch)
