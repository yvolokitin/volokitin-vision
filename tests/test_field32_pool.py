"""Verify the frozen person panel's clustered AP without models or image files."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from benchmarks import field32_pool as pool
from volokitin_vision.detectors import Category, Detection
from volokitin_vision.evaluation import average_precision

BOX = (0, 0, 10, 10)
MISS = (20, 20, 30, 30)


def frame(*boxes):
    return SimpleNamespace(width=32, height=32, boxes=[(1, b) for b in boxes])


def detection(score, box=BOX):
    return Detection(1, "person", score, box, 0, (0, 0, 32, 32))


class PoolTests(unittest.TestCase):
    def test_group_weights_match_full_evaluator_on_repeated_frames(self):
        a, b, c, d = ("a", 1), ("a", 2), ("c", 1), ("d", 1)
        frames = {d: frame(BOX), c: frame(BOX, MISS), b: frame(), a: frame(BOX)}
        pred = {
            d: [],
            c: [detection(0.91, MISS), detection(0.6, (2, 0, 12, 10))],
            b: [detection(0.91)],
            a: [detection(0.93, MISS), detection(0.90), detection(0.50)],
        }
        ids = {a: 0, b: 0, c: 1, d: 2}
        ranked = pool.prepare(frames, pred, ids)
        for w in ([1, 1, 1], [1, 2, 0], [3, 0, 1], [0, 1, 4], [0, 0, 3]):
            copies = {(k, i): k for k in frames for i in range(w[ids[k]])}
            actual = pool.weighted_ap(ranked, np.array(w), np.array([1, 2, 1]))
            expected = average_precision(
                {s: frames[k].boxes for s, k in copies.items()},
                {s: pred[k] for s, k in copies.items()},
                [Category(1, "person", 0)],
            )
            self.assertAlmostEqual(actual.mean(), expected["ap"])
            self.assertAlmostEqual(actual[0], expected["ap50"])

    def test_ap75_and_empty_predictions(self):
        frames = {0: frame(BOX)}
        for ds, answer in (
            ([], 0),
            ([detection(0.25)], 1),
            ([detection(0.9, (2, 0, 12, 10))], 0),
        ):
            ranked = pool.prepare(frames, {0: ds}, {0: 0})
            v = pool.weighted_ap(ranked, np.array([1]), np.array([1]))
            self.assertEqual(v[5], answer)

    def test_rejects_missing_frame_rank_reversal_and_overflow(self):
        for pred in (
            {},
            {0: [detection(0.3), detection(0.5)]},
            {0: [detection(0.5)] * 501},
        ):
            with self.assertRaises(ValueError):
                pool.prepare({0: frame(BOX)}, pred, {0: 0})

    def test_changed_evidence_rejected_before_unpacking(self):
        with TemporaryDirectory() as where:
            path = Path(where)
            (path / "plan.json").write_bytes(b"{}")
            (path / "predictions.bin").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "General"):
                pool.field(path, "General", {})

    def test_stratified_paired_intervals_exclude_original_and_omissions(self):
        w = pool.resample([2, 2, 15])
        self.assertEqual(w.shape, (2020, 19))
        np.testing.assert_array_equal(w, pool.resample([2, 2, 15]))
        np.testing.assert_array_equal(w[0], 1)
        np.testing.assert_array_equal(w[1:20], 1 - np.eye(19))
        for start, stop in ((0, 2), (2, 4), (4, 19)):
            np.testing.assert_array_equal(w[20:, start:stop].sum(1), stop - start)
        reference = np.arange(len(w), dtype=float)
        delta = np.r_[7, np.full(19, -100), np.arange(2000)]
        result = pool.intervals({pool.RF: reference, "model": reference + delta}, 19)
        self.assertEqual(result["model"]["delta"], 7)
        np.testing.assert_allclose(result["model"]["percentile_95"], [49.975, 1949.025])
