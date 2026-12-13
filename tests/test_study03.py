"""Regression tests for validation-only selection and the paired study ledger."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from vv import capture03, check03, controls03, manifest03, study03, timing03, windows03


class StudyTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.manifest = self.root / "manifest.json"
        self.cfg = dict(target=.73, sensitivity_targets=[.70, .75, .80], seed=42,
                        repeats=1, warmup_frames=2, precision_tolerance_pp=1,
                        max_recall_loss_pp=2, min_speedup=2)
        self.sources = [
            dict(id=i, split=s, file_name=f"{i:05}.jpg", group=s, width=3840, height=2160,
                 boxes=[[0,0,10,10]]+([] if i == 1 else [[100,100,10,10]]))
            for i,s in enumerate(("validation", "evaluation", "excluded"), 1)]
        manifest03.save(self.manifest, dict(frames=self.sources))
        (self.root / "heat").mkdir()
        (self.root / "candidates").mkdir()
        heat = np.full((68,120), .02, dtype=np.float32)
        views = capture03.plans((3840,2160), {"v1":heat,"v2":heat})
        # Identical candidate in several overlapping crops exercises NMS during replay.
        chunks = {f"{s}_{x}_{y}": np.array([[0,0,10,10,.85]]) for s, xy in views.values() for x,y in xy}
        for i in range(1,4):
            np.savez(self.root / f"heat/{i:05}.npz", v1=heat, v2=heat)
            np.savez(self.root / f"candidates/{i:05}.npz", **chunks)

    def test_refuse_evaluation_and_tampered_frozen_points(self):
        with self.assertRaisesRegex(ValueError, "validation"):
            study03.validation(self.sources, self.root, self.cfg, self.manifest)
        lock, _ = study03.validation(self.sources[:1], self.root, self.cfg, self.manifest)
        lock["thresholds"]["grid"] = .85
        frozen = self.root / "bad.json"
        manifest03.save(frozen, lock)
        with self.assertRaisesRegex(ValueError, "thresholds"):
            study03.validation(self.sources[:1], self.root, self.cfg, self.manifest, frozen)

    def test_pairing_summary_and_each_false_negative(self):
        lock, counts = study03.validation(self.sources[:1], self.root, self.cfg, self.manifest)
        self.assertEqual(lock["thresholds"]["pilot02"], .25)
        methods, frames = study03.score(self.sources, self.root, lock, counts)
        self.assertEqual([x["id"] for x in frames], [2])
        for key in windows03.LABELS:
            frames[0]["results"][key]["seconds"] = .10 if key=="grid" else .05
        timing03.summary(methods, frames, self.cfg, self.root)
        self.assertTrue(methods["dynamic"]["evaluation"]["meets_goal"])
        self.assertEqual(methods["dynamic"]["evaluation"]["fps"], 20.)
        manifest03.save(self.root / "report.json", dict(methods=methods, frames=frames))
        study03.write_csv(self.root / "timings.csv", [
            dict(id=2, method=k, ms=100 if k=="grid" else 50) for k in windows03.LABELS])
        with patch.object(check03, "validate", return_value=self.sources):
            groups, totals = check03.check(self.root, self.root)
        self.assertEqual(len(groups), 3 * len(windows03.LABELS))
        self.assertEqual(sum(r["fn"] for r in totals), 2 * len(windows03.LABELS))
        with (self.root / "frames.csv").open() as file:
            table = list(csv.DictReader(file))
        self.assertIn("fn_threshold", table[0])
        self.assertIn("threshold", table[0])

    def test_controls_use_registered_thresholds_and_the_same_frames(self):
        lock, counts = study03.validation(self.sources[:1], self.root, self.cfg, self.manifest)
        methods, _ = study03.score(self.sources, self.root, lock, counts)
        for tag in controls03.CONTROLS:
            cfg, measured, frames = controls03.evaluate(tag, self.root, self.sources, lock, methods)
            self.assertEqual(list(measured), list(controls03.CONTROLS[tag]))
            self.assertEqual([x["id"] for x in frames], [2])
            for key, threshold in cfg["thresholds"].items():
                intended = .25 if tag=="frozen25" else lock["indices"]["0.8"][key] / 400
                self.assertEqual(threshold, intended)
                self.assertEqual(measured[key]["evaluation"]["fn"], 1)

    def test_both_barriers_bracket_the_live_path(self):
        events = []
        def sync():
            events.append("sync")
        def fake(*args):
            events.append("detect")
            return np.empty((0,5)), 1024, [(0,0)]
        with patch.object(timing03, "detect", fake):
            list(timing03.paired(None, None, sync, Image.new("RGB",(4,4)),
                                 ["grid","fixed"], {"grid":.25, "fixed":.2}))
        self.assertEqual(events, ["sync","detect","sync"] * 2)


if __name__ == "__main__":
    unittest.main()
