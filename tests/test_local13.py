"""Pilot 13 checks for paired phase success, dispersion, and frozen measurements."""
from __future__ import annotations

import csv
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from benchmarks import compare12 as c, local13 as local, phase12 as p


def sources():
    return [dict(group=group, frame=i, annotation=i, sequence="seq", track=i,
                 x=400., y=300., w=h/2, h=h, mx=400., my=300., mw=h/2, mh=h)
            for i, (group, h) in enumerate((("uav-lakeside", 16.), ("uav-residential", 32.)))]


def logits():
    values = np.zeros((2, len(p.VIEWS), 17, 3, 3, 3, 5), np.float32)
    for i, phase in enumerate(p.PHASES):
        # Place the central prediction exactly at the shifted object's center.
        values[:, :, i, 0, 1, 1, 1:3] = 1.5*np.arctanh((np.array(phase)-2)/6)
    values[:, :, -1] = values[:, :, 0]
    return values


class PairedMetricsTests(unittest.TestCase):
    def test_exact_pair_probability_excludes_self_pairs_and_full_stride(self):
        values = logits()
        flags = np.zeros((2, len(p.VIEWS), 16), bool)
        flags[0, 0, :1] = flags[0, 1, :2] = flags[0, 2, :8] = flags[0, 3] = True
        values[:, :, -1] = 40
        result = local.paired_metrics(values, sources(), flags)
        np.testing.assert_allclose(result["pair_hit"][0, :4], [0, 1/120, 28/120, 1])
        np.testing.assert_array_equal(result["pair_hit"][1], 0)
        for key in ("center_l1_px", "size_l1_px", "score_l1"):
            np.testing.assert_allclose(result[key], 0., atol=1e-6)
        with self.assertRaises(ValueError):
            local.paired_metrics(values, sources(), np.zeros((2, len(p.VIEWS), 17), bool))

    def test_central_cell_uses_all_pairs_and_original_units(self):
        values = logits()
        values[:, :, 0, 0, 1, 1, 0] = math.log(3)
        values[:, :, 0, 0, 1, 1, 1] = 1.5*np.arctanh(-1/6)  # one source-view pixel to the right
        values[:, :, 0, 0, 1, 1, 3] = 2.5*np.arctanh(math.log(2)/2.5)  # width 8 to 16
        values[:, :, :, 0, 2, 2, 0] = 8.  # the selected candidate is elsewhere
        values[:, :, :, 2] = 4.
        flags = np.zeros((2, len(p.VIEWS), 16), bool)
        result = local.paired_metrics(values, sources(), flags)
        # 15 of 120 pairs include the perturbed cell. Only one of two axes changes.
        np.testing.assert_allclose(result["center_l1_input_px"], 1/16, atol=1e-7)
        np.testing.assert_allclose(result["size_l1_input_px"], 8/16, atol=1e-7)
        np.testing.assert_allclose(result["score_l1"], .25/8, atol=1e-7)
        for j, height in enumerate([*p.HEIGHTS, 16]):
            factor = np.array([16., 32.])/height
            np.testing.assert_allclose(result["center_l1_px"][:, j], factor/16, atol=1e-6)
            np.testing.assert_allclose(result["size_l1_px"][:, j], factor/2, atol=1e-6)

    def test_track_weighted_summary_retains_all_pilot12_metrics(self):
        raw, records = logits(), sources()
        measures = c.measure(raw, records)
        measures["hit"][0] = True
        measures["hit"][1] = False
        paired = local.paired_metrics(raw, records, measures["hit"])
        rows = list(local.summarize("control", 42, records, measures, paired))
        for row, original in zip(rows, c.summarize(42, records, measures), strict=True):
            self.assertEqual({k: row[k] for k in original}, original)
            expected = {"all": .5, "uav-lakeside": 1., "uav-residential": 0.}
            self.assertEqual(row["pair_hit"], expected[row["group"]])
            self.assertEqual(row["method"], "control")


class LocalProtocolTests(unittest.TestCase):
    def test_stride_warning_and_rejection_apply_to_both_controls(self):
        raw = logits()
        self.assertEqual(local.stride_error(raw), 0.)
        raw[1, 2, -1, 2, 0, 1, 4] = 2e-4
        with self.assertWarns(RuntimeWarning):
            self.assertGreater(local.stride_error(raw), 1e-4)
        raw[1, 2, -1, 1, 0, 1, 4] = 2e-3
        with self.assertRaisesRegex(ValueError, "Full-cell"):
            local.stride_error(raw)
        raw[0, 0, 3, 0, 0, 0, 0] = np.nan
        for invalid in (raw, raw[:, :, :16], raw.astype(np.float64)):
            with self.assertRaisesRegex(ValueError, "Invalid"):
                local.stride_error(invalid)

    def test_validate_method_pair(self):
        first = dict(seed=42, steps=3000, anchor=[8., 16.], method="control", weight=0.,
                     batches_sha256="b", train_sha256="t", torch="cpu", initial_sha256="i", final_sha256="f")
        second = dict(first, method="consistent", weight=.25, final_sha256="g")
        local.validate_pair(42, first, second)
        for key, value in (("seed", 91), ("steps", 500), ("weight", 0), ("method", "control"),
                           ("initial_sha256", "j"), ("batches_sha256", "c"), ("train_sha256", "x"),
                           ("anchor", [8., 32.]), ("final_sha256", "f")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                local.validate_pair(42, first, dict(second, **{key: value}))

    def test_per_run_files_are_bound_to_model_and_each_other(self):
        raw = logits()
        info = dict(seed=42, method="control", checkpoint_sha256="checkpoint", final_sha256="weights")
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            run, metrics = local.save_run(output, info, sources(), raw)
            self.assertEqual(len(metrics), len(p.VIEWS)*3)
            self.assertEqual(run["checkpoint_sha256"], "checkpoint")
            self.assertFalse(run["stride_warning"])
            path = output/"raw-control-42.npy"
            self.assertEqual(run["raw_sha256"], p.sha(path))
            np.testing.assert_array_equal(np.load(path, allow_pickle=False), raw)
            for prefix, total in (("trials", 2*8*16), ("tracks", 2*8)):
                table = output/f"{prefix}-control-42.csv"
                self.assertEqual(run[prefix+"_sha256"], p.sha(table))
                with table.open() as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual(len(rows), total)
                self.assertTrue(all(r["method"] == "control" and r["seed"] == "42" for r in rows))
