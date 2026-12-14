"""Verify pairs, partial clipping and dense checks for the Pilot 13 collector."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from benchmarks import full13 as exp, geometry10 as geo, phase12


class FullFrameCollectorTests(unittest.TestCase):
    def setUp(self):
        self.frame = SimpleNamespace(image_id=74, width=100, height=60, pixel_sha256="hash",
                                     annotation_ids=(1, 2), boxes=[(1, (90., 10., 99., 19.)),
                                                                   (1, (15., 10., 30., 22.))])
        self.shift = dict(image_id=74, x=-1, y=2, dropped=1)
        self.report = dict(dx=3, dy=2, checkpoint_sha256="model", shifts=[self.shift],
                           tiny={"all": dict(gt=1, fixed=0, hit500=1)})
        self.rows = [dict(dx=3, dy=2, frame=74, annotation=ann, height=h, fixed=ann-1, hit500=1)
                     for ann, h in ((1, 9.), (2, 12.))]

    def test_strict_height_cutoff_and_negative_residue(self):
        exp.check_phase([self.frame], 3, 2, self.report, self.rows, "model")
        for error in (dict(x=3), dict(image_id=75), dict(dropped=-1), dict(dropped=501)):
            with self.assertRaisesRegex(ValueError, "shift"):
                exp.check_phase([self.frame], 3, 2, dict(self.report, shifts=[dict(self.shift, **error)]),
                                self.rows, "model")

    def test_changed_phase_model_or_annotations(self):
        for error in (dict(dx=2), dict(checkpoint_sha256="different"), dict(shifts=[])):
            with self.assertRaisesRegex(ValueError, "identity"):
                exp.check_phase([self.frame], 3, 2, dict(self.report, **error), self.rows, "model")
        for changed in (self.rows[:-1], self.rows[::-1], self.rows+self.rows):
            with self.assertRaisesRegex(ValueError, "label"):
                exp.check_phase([self.frame], 3, 2, self.report, changed, "model")
        self.rows[0]["hit500"] = 0
        with self.assertRaisesRegex(ValueError, "counts"):
            exp.check_phase([self.frame], 3, 2, self.report, self.rows, "model")

    def test_no_dropped_prediction_at_zero(self):
        report = dict(self.report, dx=0, dy=0, shifts=[dict(self.shift, x=0, y=0)])
        with self.assertRaisesRegex(ValueError, "shift"):
            exp.check_phase([self.frame], 0, 0, report, [dict(r, dx=0, dy=0) for r in self.rows], "model")

    def test_coverage_needs_each_horizontal_control_and_same_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"predictions.jsonl"
            path.write_text(json.dumps(dict(image_id=74, pixel_sha256="hash"))+"\n")
            report = dict(predictions_sha256=phase12.sha(path))
            args = (None, [self.frame], {74: None}, path.parent, report, self.rows)
            rows = [dict(frame=74, annotation=1, shift=s, matched=None if s else 1) for s in geo.SHIFTS]
            with patch.object(exp.coverage12, "scan", return_value=rows):
                self.assertEqual(exp.zero_coverage(*args), rows)
            for bad in (rows[:-1], rows+[rows[-1]], [dict(rows[0], matched=0), *rows[1:]]):
                with patch.object(exp.coverage12, "scan", return_value=bad):
                    with self.assertRaisesRegex(ValueError, "coverage"):
                        exp.zero_coverage(*args)
            path.write_text("changed")
            with self.assertRaisesRegex(ValueError, "predictions"):
                exp.zero_coverage(*args)
