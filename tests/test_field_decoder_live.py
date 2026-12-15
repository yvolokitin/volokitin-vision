"""Verify the development lock and reserve evidence before exporting a decoder."""

import hashlib
import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tools.night09 import sha


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


@unittest.skipUnless(
    find_spec("torch") and find_spec("torchvision"), "Requires Field dependencies"
)
class DecoderPromotion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from benchmarks import field_decoder_live as live

        cls.live = live

    def setUp(self):
        live = self.live
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.parent = self.work / "base.pt"
        self.parent.write_bytes(b"fixture")
        self.enterContext(patch.object(live, "PARENT", sha(self.parent)))
        self.output = self.work / "bundle.zip"
        self.export = self.enterContext(patch.object(live.bundle, "export"))
        self.lock = self.work / "selection.json"
        self.confirm = self.work / "confirmation.json"
        self.winner = "context-scores"

        plan = self.work / "plan.txt"
        plan.write_bytes(
            Path(live.__file__).with_name("field-decoder-plan.txt").read_bytes()
        )
        caches = {}
        for split in ("train", "dev", "reserve"):
            manifest = self.work / "cache" / split / "manifest.json"
            save(manifest, {"split": split})
            caches[split] = sha(manifest)
        heads = {"compact": live.PARENT, "compact100": live.QUALITY}
        (self.work / "fit").mkdir()
        for arm, (kind, _) in live.ARMS.items():
            path = self.work / "fit" / (kind + ".pt")
            path.write_bytes(kind.encode())
            heads[arm] = sha(path)

        def protocol(part):
            return {
                "split": part,
                "frames": 512 if part == "dev" else 1654,
                "evaluated_classes": 79 if part == "dev" else 80,
                "category": "COCO-80",
                "labels_sha256": live.TRAIN_SHA256,
                "holdout_sha256": live.SELECTION_SHA256,
                "selection_sha256": live.SPLITS[part],
            }

        def report(part, arm, ap):
            folder = self.work / part / arm
            stream = folder / "predictions.jsonl"
            save(stream, {"fixture": [part, arm]})
            source = {
                "checkpoint_sha256": heads[arm],
                "predictions_sha256": sha(stream),
            }
            path = folder / "report.json"
            save(
                path,
                {
                    **protocol(part),
                    **source,
                    "parent_sha256": live.PARENT,
                    "plan_sha256": live.PLAN,
                    "cache_sha256": caches[part],
                    "arm": arm,
                    "metrics": {"AP": ap},
                    "maxDets": 100,
                },
            )
            return {"AP": ap, "report": sha(path), "checkpoint": heads[arm]}, source

        self.selected = {
            "plan": live.PLAN,
            "training": caches["train"],
            "eligible": True,
            "winner": self.winner,
            "records": {
                arm: report("dev", arm, 42 if arm == self.winner else 41)[0]
                for arm in heads
            },
        }
        save(self.lock, self.selected)
        weights = live.sample_counts(1654, 1000, 20261215)
        self.confirmed = {
            **protocol("reserve"),
            "selection": sha(self.lock),
            "winner": self.winner,
            "eligible": True,
            "base": 41.0,
            "candidate": 41.25,
            "delta": 0.25,
            "metric": "AP",
            "draws": 1000,
            "seed": 20261215,
            "generator": "PCG64",
            "weights_sha256": hashlib.sha256(
                weights.astype("<i4", copy=False).tobytes()
            ).hexdigest(),
            "base_source": report("reserve", "compact100", 41.0 + 1e-14)[1],
            "candidate_source": report("reserve", self.winner, 41.25)[1],
        }
        save(self.confirm, self.confirmed)
        self.head = heads[self.winner]

    def promote(self):
        return self.live.export_selected(self.work, self.parent, self.output)

    def test_only_confirmed_mode_and_head(self):
        self.promote()
        self.export.assert_called_once_with(
            self.parent, self.work / "fit/context.pt", "scores", self.output
        )

    def test_wrong_protocol_or_source_or_ap(self):
        record = self.confirmed
        for patch_fields in [
            {"split": "dev"},
            {"frames": 512},
            {"selection_sha256": "f" * 64},
            {"weights_sha256": "f" * 64},
            {"eligible": 1},
            {"winner": "context-joint"},
            {"delta": -0.5},
            {"base": 40.0, "delta": 1.25},
            {"candidate": 41.5, "delta": 0.5},
            {"candidate": float("inf")},
            {"base_source": {**record["base_source"], "checkpoint_sha256": "f" * 64}},
            {
                "candidate_source": {
                    **record["candidate_source"],
                    "predictions_sha256": "f" * 64,
                }
            },
        ]:
            save(self.confirm, {**record, **patch_fields})
            with self.subTest(patch=patch_fields), self.assertRaises(ValueError):
                self.promote()
        self.export.assert_not_called()

    def test_changed_stream_checkpoint_or_dev_evidence(self):
        for name in [
            "reserve/context-scores/predictions.jsonl",
            "reserve/compact100/predictions.jsonl",
            "dev/local-joint/report.json",
            "fit/context.pt",
            "cache/train/manifest.json",
        ]:
            path = self.work / name
            original = path.read_bytes()
            path.write_bytes(original + b" ")
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.promote()
            path.write_bytes(original)
        self.export.assert_not_called()

    def test_cannot_relabel_the_winner_even_with_updated_lock_hash(self):
        save(self.lock, {**self.selected, "winner": "context-joint"})
        save(
            self.confirm,
            {**self.confirmed, "winner": "context-joint", "selection": sha(self.lock)},
        )
        with self.assertRaisesRegex(ValueError, "best eligible"):
            self.promote()
        self.export.assert_not_called()

    def test_rounding_cannot_promote_a_tied_pair(self):
        path = self.work / "reserve/context-scores/report.json"
        report = json.loads(path.read_bytes())
        report["metrics"]["AP"] = 41.0 + 1e-14
        save(path, report)
        candidate = 41.0 + 1e-13
        save(
            self.confirm,
            {**self.confirmed, "candidate": candidate, "delta": candidate - 41.0},
        )
        with self.assertRaisesRegex(ValueError, "positive confirmation"):
            self.promote()
        self.export.assert_not_called()

    def test_live_mode_guard_and_external_implementation(self):
        live = self.live
        self.output.write_bytes(b"fixture")
        parent = SimpleNamespace(weights_sha256=live.PARENT, recipe={})
        model = SimpleNamespace(
            parent=parent,
            kind="context",
            mode="joint",
            meta={"head": self.head},
            params=42,
        )
        with (
            patch.object(live.bundle, "load", return_value=model),
            patch.object(live.score, "evaluate", return_value={"metrics": {}}) as score,
            patch("builtins.print"),
        ):
            for mode, head in [("joint", self.head), ("scores", "a" * 64)]:
                model.mode = mode
                model.meta["head"] = head
                with self.assertRaisesRegex(ValueError, "confirmed model"):
                    live.evaluate(
                        live.bundle, self.work, self.output, "cpu", self.work / "val"
                    )
            score.assert_not_called()
            other = SimpleNamespace(
                FORMAT="other",
                load=Mock(
                    return_value=SimpleNamespace(parent=parent, params=2, meta={})
                ),
            )
            live.evaluate(other, self.work, self.output, "cpu", self.work / "other")
            self.assertEqual(score.call_args.args[4]["recipe"]["format"], "other")
            model.meta["head"] = self.head
            live.evaluate(live.bundle, self.work, self.output, "cpu", self.work / "val")
            self.assertEqual(score.call_count, 2)
