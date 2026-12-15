"""Synthetic COCO protocol checks. No checkpoints or downloaded data needed."""

import hashlib
import json
import shutil
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np

from benchmarks import field32_bootstrap as paired
from benchmarks import field_decoder_score as score
from benchmarks import field_dev
from tools.night09 import encode


@unittest.skipUnless(find_spec("pycocotools"), "Requires COCO evaluator")
class DecoderScore(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.out = self.root / "eval"
        self.meta = {"checkpoint_sha256": "a" * 64, "parameters": 42, "recipe": {}}
        labels = self.root / "annotations/instances_train2017.json"
        labels.parent.mkdir()
        ids = [1, 2, 4]
        self.data = {
            "images": [
                {"id": k, "file_name": f"{k}.jpg", "width": 40, "height": 32}
                for k in reversed(ids)
            ],
            "categories": [{"id": i, "name": n} for i, n in field_dev.VOCAB],
            "annotations": [
                {
                    "id": i,
                    "image_id": key,
                    "category_id": cls,
                    "bbox": [3, 5, 37, 27],
                    "area": 999,
                    "iscrowd": int(cls == 2),
                }
                for i, (key, cls) in enumerate(
                    [(k, 1) for k in ids] + [(1, 90), (1, 2)], 1
                )
            ],
        }
        labels.write_text(json.dumps(self.data))
        digest = hashlib.sha256(encode(ids)).hexdigest()
        self.enterContext(
            patch.object(field_dev.protocol, "TRAIN_SHA256", paired.sha(labels))
        )
        self.enterContext(patch.dict(field_dev.SPLITS, {"dev": digest}))
        self.enterContext(
            patch.object(field_dev, "partition", return_value={"dev": ids})
        )
        self.person = np.array([[3, 5, 40, 32, 0, 0.9]])
        self.both = np.array([[3, 5, 40, 32, 79, 0.9], *self.person])
        self.empty = np.empty((0, 6))
        self.frames = [(1, self.both), (2, self.person), (4, self.person)]

    def test_sparse_classes_ranking_stream_and_empty_frame(self):
        frames = [*self.frames[:2], (4, self.empty)]
        report = score.evaluate(self.root, "dev", iter(frames), self.out, self.meta)
        self.assertAlmostEqual(report["metrics"]["AP"], 50 * (1 + 67 / 101))
        self.assertEqual(report["evaluated_classes"], 2)
        self.assertIsNone(report["by_category"][1]["ap"])  # crowd only
        self.assertAlmostEqual(report["by_category"][79]["ap"], 100)
        self.assertEqual(json.loads((self.out / "report.json").read_bytes()), report)
        path = self.out / "predictions.jsonl"
        rows = paired.predictions(
            path, field_dev.prepare(self.root).gt, report["predictions_sha256"]
        )
        self.assertEqual([r["category_id"] for r in rows], [90, 1, 1])
        self.assertEqual(rows[0]["bbox"], [3, 5, 37, 27])
        self.assertEqual(
            json.loads(path.read_bytes().splitlines()[-1]), {"id": 4, "rows": []}
        )
        with self.assertRaises(FileExistsError):
            score.evaluate(self.root, "dev", self.frames, self.out, self.meta)

    def test_rows_and_frame_order_are_strict(self):
        invalid = [
            self.frames[1:],
            self.frames[:2],
            self.frames + self.frames[:1],
            [self.frames[0], *self.frames[:2]],
            [(True, self.empty), *self.frames[1:]],
        ]
        bad = [
            np.ones((1, 5)),
            np.zeros(6),
            np.ones((101, 6)),
            self.person.astype(str),
            self.person.astype(complex),
            self.person.tolist(),
            np.ma.masked_array(self.person),
            np.vstack((self.person, [3, 5, 40, 32, 0, 1])),
        ]
        for col, value in [
            (0, -1),
            (1, 32),
            (2, 3),
            (2, 41),
            (3, 33),
            (4, -1),
            (4, 0.5),
            (4, 80),
            (5, 0),
            (5, 1.01),
            (5, np.nan),
            (1, np.inf),
        ]:
            row = self.person.copy()
            row[0, col] = value
            bad.append(row)
        invalid.extend([(1, row), *self.frames[1:]] for row in bad)
        for i, frames in enumerate(invalid):
            dest = self.out / str(i)
            with self.subTest(case=i), self.assertRaises(ValueError):
                score.evaluate(self.root, "dev", frames, dest, self.meta)
            self.assertFalse((dest / "report.json").exists())
            self.assertFalse((dest / "predictions.jsonl").exists())

    def test_no_metadata_override_or_wrong_split(self):
        for key in [
            "metrics",
            "AP",
            "AR100",
            "frames",
            "labels_sha256",
            "split",
            "maxDets",
            "by_category",
            "predictions_sha256",
            "checkpoint_sha256",
            "parameters",
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                score.evaluate(
                    self.root, "dev", self.frames, self.out, {**self.meta, key: False}
                )
        with self.assertRaises(ValueError):
            score.evaluate(self.root, "train", self.frames, self.out, self.meta)
        with self.assertRaises(ValueError):
            score.bootstrap(self.root, "val2017", self.out, self.out)

    def test_val_transfer_format_with_synthetic_inputs(self):
        labels = self.root / "annotations/instances_val2017.json"
        self.data["images"] = [
            {"id": i, "width": 40, "height": 32} for i in range(5000)
        ]
        labels.write_text(json.dumps(self.data))
        with self.assertRaisesRegex(ValueError, "original COCO"):
            score.evaluate(self.root, "val2017", [], self.out, self.meta)
        frames = ((i, self.person if i == 1 else self.empty) for i in range(5000))
        metrics = {k: 10 for k in paired.KEYS}
        categories = [{"ap": 10}] * 80
        with (
            patch.object(paired, "VAL_SHA", paired.sha(labels)),
            patch.object(field_dev, "_score", return_value=(metrics, categories)),
        ):
            score.evaluate(self.root, "val2017", frames, self.out, self.meta)
            scores, provenance = paired.read_report(self.out)
            gt = score._dataset(self.root, "val2017")[0].gt
            rows = paired.predictions(
                self.out / "predictions.jsonl", gt, provenance["predictions_sha256"]
            )
        self.assertEqual(scores, metrics)
        self.assertEqual([r["image_id"] for r in rows], [1])

    @unittest.skipUnless(
        sys.platform in ("darwin", "linux") and shutil.which("cc"), "Requires C11"
    )
    def test_paired_resampling_zero_vs_perfect_and_tampering(self):
        base = self.root / "empty"
        blank = [(k, self.empty) for k, _ in self.frames]
        score.evaluate(self.root, "dev", blank, base, self.meta)
        report = score.evaluate(self.root, "dev", self.frames, self.out, self.meta)

        def compare():
            return score.bootstrap(self.root, "dev", base, self.out, draws=20)

        result = compare()
        self.assertEqual(result["evaluated_classes"], 2)
        self.assertGreater(result["draws_missing_classes"], 0)
        self.assertEqual(result["base"], 0)
        self.assertAlmostEqual(result["delta"], 100)
        np.testing.assert_allclose(result["interval95"], [100, 100])
        path = self.out / "report.json"
        path.write_text(json.dumps({**report, "metrics": {"AP": 91}}))
        with self.assertRaisesRegex(ValueError, "Reported AP"):
            compare()
        path.write_text(json.dumps({**report, "selection_sha256": "a" * 64}))
        with self.assertRaisesRegex(ValueError, "protocol"):
            compare()
        path.write_text(json.dumps(report))
        stream = self.out / "predictions.jsonl"
        stream.write_bytes(stream.read_bytes().replace(b"0.9", b"0.8"))
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            compare()
