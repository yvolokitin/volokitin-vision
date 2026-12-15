"""The VV Query decision must be fixed from complete dev evidence alone."""

import json
import math
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch


@unittest.skipUnless(
    find_spec("torch") and find_spec("torchvision"), "Requires field extra"
)
class QuerySelection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from benchmarks import query_select

        cls.q = query_select

    def setUp(self):
        self.run = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def choices(self, first, complete):
        return {
            name: {
                "scores": {"margins": 57.0, "motion": 58.0, "joint": value},
                "primary": "joint",
                "dev_control": 59.0,
            }
            for name, value in (("first", first), ("complete", complete))
        }

    def test_exact_ties_and_unrounded_gaps(self):
        q = self.q
        self.assertEqual(q.winner(self.choices(59.6432713, 59.6393590)), "first")
        self.assertEqual(q.winner(self.choices(60.0, 60.0)), "complete")
        self.assertEqual(q.winner(self.choices(math.nextafter(60, 61), 60)), "first")
        self.assertEqual(q._best(dict.fromkeys(q.SIDES, 59.3), q.SIDES), 640)
        self.assertEqual(q._best(dict.fromkeys(q.KINDS, 59.3), q.KINDS), "joint")

    def test_no_gain_incomplete_or_forged_decisions_cannot_advance(self):
        q = self.q
        with self.assertRaisesRegex(ValueError, "No dev gain"):
            q.winner(self.choices(59, 58.5))
        inconsistent = self.choices(60, 59)
        inconsistent["complete"]["dev_control"] = 58.0
        with self.assertRaisesRegex(ValueError, "controls"):
            q.winner(inconsistent)
        for value in (True, None, float("nan"), float("inf"), -0.5, 120):
            with self.assertRaises(ValueError):
                q.winner(self.choices(value, 60.0))
        for key in ("first", "complete"):
            choices = self.choices(61, 60)
            choices[key]["primary"] = "motion"
            with self.assertRaisesRegex(ValueError, "primary"):
                q.winner(choices)
            del choices[key]
            with self.assertRaisesRegex(ValueError, "both"):
                q.winner(choices)
        with self.assertRaises(ValueError):
            q._best({"motion": 60, "joint": 59}, q.KINDS)

    def test_prediction_digest_and_ap_replayed_for_losing_heads_too(self):
        q = self.q
        stream = self.run / "predictions.jsonl"
        stream.write_bytes(b"fixture")
        report = {"metrics": {"AP": 52}, "predictions_sha256": q.sha(stream)}
        path = self.run / "report.json"
        path.write_text(json.dumps(report))

        def replay(_ds, _head, _x, _kind, out):
            out.mkdir()
            (out / "report.json").write_text(json.dumps(report))

        with patch.object(q.fit, "score", side_effect=replay):
            self.assertEqual(q._replay(None, None, "motion", None, self.run), report)
            path.write_text(json.dumps({**report, "metrics": {"AP": 52.01}}))
            with self.assertRaisesRegex(ValueError, "predictions or scores"):
                q._replay(None, None, "motion", None, self.run)
            path.write_text(json.dumps(report))
            stream.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "predictions or scores"):
                q._replay(None, None, "motion", None, self.run)

    def test_check_train_count_sha_and_legacy_first_series(self):
        q = self.q
        path = self.run / "joint.pt"
        info = path.with_suffix(".json")
        head = q.fit.QueryHead("joint")
        record = {
            "format": q.fit.FORMAT,
            "origin": q.source.WEIGHTS,
            "side": 640,
            "kind": "joint",
            "image_sha": q.TRAIN_IDS,
            "seed": q.source.SEED,
            "training_images": 12288,
            "loss": [0.2] * 6,
            "cache_sha": "abc",
            "head_parameters": sum(p.numel() for p in head.parameters()),
            "trainable": sum(p.numel() for p in head.parameters() if p.requires_grad),
        }
        q.torch.save({**record, "state": head.state_dict()}, path)
        info.write_text(json.dumps({**record, "sha256": q.sha(path)}))
        train = {"side": 640, "queries": 100, "sha256": "abc"}
        self.assertEqual(q._head(self.run, "joint", train)[1], q.sha(path))
        for bad in ({"queries": 300}, {"sha256": "other"}, {"side": 704}):
            with self.assertRaisesRegex(ValueError, "training record"):
                q._head(self.run, "joint", {**train, **bad})
        info.write_text(json.dumps({**record, "sha256": "other"}))
        with self.assertRaisesRegex(ValueError, "training record"):
            q._head(self.run, "joint", train)

    def test_read_only_default_frozen_plan_and_no_retroactive_lock(self):
        q = self.q
        (self.run / "plan.txt").write_text("different plan")
        with self.assertRaisesRegex(ValueError, "plan"):
            q.select(self.run, None)
        path = self.run / "locked.json"
        expected = {"selected": "first"}
        with patch.object(q, "select", return_value=expected):
            with self.assertRaises(FileNotFoundError):
                q.lock(self.run, None)
            self.assertFalse(path.exists())
            q.lock(self.run, None, write=True)
            self.assertEqual(q.lock(self.run, None), expected)
            with self.assertRaises(ValueError):
                q.lock(self.run, None, write=True)
            path.write_text('{"selected":"complete"}')
            with self.assertRaisesRegex(ValueError, "differs"):
                q.lock(self.run, None)
            path.write_text('{"selected":"complete","selected":"first"}')
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                q.lock(self.run, None)
            path.unlink()
            (self.run / "full/reserve-640").mkdir(parents=True)
            with self.assertRaisesRegex(ValueError, "Reserve"):
                q.lock(self.run, None, write=True)

    def test_exported_tensors_must_match_the_selected_head_and_source(self):
        q = self.q
        folder = self.run / "complete"
        folder.mkdir()
        (folder / "model.pt").write_bytes(b"fixture")
        selected = folder / "motion.pt"
        selected.write_bytes(b"head")
        choice = {"primary": "motion", "side": 640, "sha256": q.sha(selected)}
        exported = q.torch.nn.Linear(1, 1)
        exported.side = 640
        exported.kind = "motion"
        expected = q.torch.nn.Linear(1, 1)
        expected.load_state_dict(exported.state_dict())
        with (
            patch.object(q.bundle, "load", return_value=exported),
            patch.object(q.fit, "restore", return_value=(None, None)),
            patch.object(q.source, "load_source", return_value=None),
            patch.object(q.bundle, "QueryDetector", return_value=expected),
        ):
            self.assertEqual(
                q._checkpoint(self.run, "complete", choice), q.sha(folder / "model.pt")
            )
            with q.torch.no_grad():
                exported.weight.add_(1)
            with self.assertRaisesRegex(ValueError, "Standalone checkpoint"):
                q._checkpoint(self.run, "complete", choice)
            selected.write_bytes(b"different head")
            with self.assertRaisesRegex(ValueError, "head changed"):
                q._checkpoint(self.run, "complete", choice)
