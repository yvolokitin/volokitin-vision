"""COCO bootstrap checks on tiny inputs, with no detector or dataset downloads."""

import ctypes
import io
import json
import shutil
import sys
import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from benchmarks import field32_bootstrap as boot


class BootstrapTests(unittest.TestCase):
    def test_require_provenance_for_native_and_transferred_predictions(self):
        with TemporaryDirectory() as work:
            path = Path(work) / "report.json"
            report = {
                "labels_sha256": boot.VAL_SHA,
                "predictions_sha256": "b" * 64,
                "frames": 5000,
                "maxDets": 100,
                "category": "COCO-80",
                "metrics": dict.fromkeys(boot.KEYS, 20.0),
            }
            for source in ("checkpoint_sha256", "packed_sha256"):
                path.write_text(json.dumps({**report, source: "a" * 64}))
                _, info = boot.read_report(path.parent)
                self.assertEqual(info[source], "a" * 64)
            path.write_text(json.dumps(report))
            with self.assertRaises(ValueError):
                boot.read_report(path.parent)

    def test_draws_and_paired_differences(self):
        for draws in (1, 10001):
            with self.assertRaises(ValueError):
                boot.sample_counts(4, draws, 0)
        weights = boot.sample_counts(7, 51, 42)
        np.testing.assert_array_equal(weights.sum(1), 7)
        np.testing.assert_array_equal(weights, boot.sample_counts(7, 51, 42))
        base = np.arange(52 * 3 * 6, dtype=float).reshape(52, 3, 6)
        base[5, 1, :] = np.nan
        for row in boot.intervals(base, base + 2):
            self.assertEqual(row[3:6], (2, 2, 2))
            self.assertEqual(row[8:10], (51, 1))
        with self.assertRaises(ValueError):
            list(boot.intervals(base, np.nan_to_num(base)))

    def test_prediction_validation_and_hashes(self):
        gt = SimpleNamespace(imgs={2: {"width": 20, "height": 10}}, cats={1})
        box = {
            "image_id": 2,
            "category_id": 1,
            "bbox": [0.0, 1.0, 20.0, 9.0],
            "score": 0.5,
        }
        with TemporaryDirectory() as work:
            path = Path(work) / "predictions.jsonl"

            def write(rows):
                path.write_text(json.dumps({"id": 2, "rows": rows}) + "\n")
                return boot.sha(path)

            self.assertEqual(boot.predictions(path, gt, write([box])), [box])
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                boot.predictions(path, gt, "0" * 64)
            for rows in (
                [box] * 101,
                [dict(box, category_id=0)],
                [dict(box, score=True)],
                [dict(box, bbox=[0.0, 0.0, 21.0, 10.0])],
                [box, dict(box, score=0.9)],
            ):
                with self.assertRaises(ValueError):
                    boot.predictions(path, gt, write(rows))
            labels = Path(work) / "annotations/instances_val2017.json"
            labels.parent.mkdir()
            labels.write_text("{}")
            args = SimpleNamespace(root=Path(work), output=Path(work) / "result")
            with self.assertRaisesRegex(ValueError, "annotations"):
                boot.run(args)
            self.assertFalse(args.output.exists())


@unittest.skipUnless(
    sys.platform in ("darwin", "linux")
    and shutil.which("cc")
    and find_spec("pycocotools"),
    "Needs a C11 compiler and pycocotools on Linux or macOS",
)
class NativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fn = boot.compile_accumulator()

    def test_c_rejects_bad_lengths_indices_counts_and_true_positive_overflow(self):
        weights = np.array([[1]], np.int32)
        gt = np.array([1], np.int32)
        ids = np.array([0, 0], np.int32)
        scores = np.array([0.6, 0.5])
        status = np.ones((10, 2), np.int8)
        out = np.full((1, 10, 101), -1.0)
        arrays = (weights, gt, ids, scores, status, np.linspace(0, 1, 101), out)
        lengths = (ctypes.c_size_t * 7)(*(x.size for x in arrays))

        def call():
            return self.fn(1, 2, 1, lengths, *arrays)

        lengths[-1] -= 1
        self.assertEqual(call(), 1)
        lengths[-1] += 1
        ids[0] = 1
        self.assertEqual(call(), 2)
        ids[0] = 0
        weights[0, 0] = 2
        self.assertEqual(call(), 4)
        weights[0, 0] = 1
        self.assertEqual(call(), 5)
        scores[0] = scores[1]
        self.assertEqual(call(), 5)
        np.testing.assert_array_equal(out, -1.0)

    def test_tied_scores_and_ignored_boxes_match_explicit_duplication(self):
        from pycocotools.cocoeval import COCOeval

        ev = COCOeval(iouType="bbox")
        ev.params.catIds = [1]
        ev.params.imgIds = list(range(5))
        ev.params.areaRng = ev.params.areaRng[:1]
        ev.params.maxDets = [100]
        ev._paramsEval = ev.params

        def item(scores, tp, ignored, n):
            matches = np.tile(np.array(tp, float), (10, 1))
            matches[6:] = 0
            return {
                "dtScores": scores,
                "dtMatches": matches,
                "dtIgnore": np.tile(np.array(ignored, bool), (10, 1)),
                "gtIgnore": np.zeros(n),
            }

        entries = [
            item([0.75, 0.75, 0.75, 0.5], [0, 1, 2, 3], [0, 0, 1, 0], 3),
            item([0.75, 0.5, 0.5, 0.3], [4, 5, 0, 0], [0, 0, 0, 1], 2),
            item([0.75, 0.5, 0.5], [0, 0, 0], [0, 0, 0], 0),
            item([], [], [], 1),
            None,
        ]
        weights = boot.sample_counts(5, 24, 17)
        weights[1] = [0, 0, 0, 0, 5]
        weights[2] = [4, 0, 1, 0, 0]
        q, gt = boot.precision(self.fn, entries, weights, ev.params.recThrs)
        self.assertEqual(gt, 6)
        with redirect_stdout(io.StringIO()):
            ev.evalImgs = entries
            np.testing.assert_array_equal(
                boot.reference(ev, weights[1])[:, :, :, 0, 0], q[:2]
            )
            self.assertIs(ev.evalImgs, entries)
            for draw, w in enumerate(weights):
                ev.evalImgs = [entries[i] for i, m in enumerate(w) for _ in range(m)]
                ev.accumulate()
                np.testing.assert_array_equal(
                    q[draw], ev.eval["precision"][:, :, 0, 0, 0]
                )
