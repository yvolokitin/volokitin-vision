"""Cross-check clustered evaluation against explicitly repeated images."""

import unittest
from importlib.util import find_spec

import numpy as np

from benchmarks import field32_uncertainty as pair
from benchmarks import vismetric17 as metric


class UncertaintyTests(unittest.TestCase):
    def test_duplicates_and_omissions_agree_with_full_rematching(self):
        names = ("a1", "a2", "b", "c")
        truth = {
            k: [[1, 1, 15, 15, 1, 1, 0, 0], [20, 20, 2, 2, 1, 2, 0, 0]] for k in names
        }
        records = {
            k: {
                "rows": [
                    [j, 1, 15, 15, 0.81 - j * 0.01, 1, -1, -1],
                    [5, 37, 10, 5, 0.82 - j * 0.07, 1, -1, -1],
                    [20 + j % 3, 20, 2, 2, 0.70 + j * 0.01, 2, -1, -1],
                ],
                "size": [100, 100],
            }
            for j, k in enumerate(names, 1)
        }
        packed = pair.events(truth, records, {k: k[0] for k in names})
        for weights in ([1, 1, 1], [1, 0, 2], [0, 0, 3], [3, 1, 0], [7, 9, 8]):
            copies = {
                f"{k}-{i}": k for k in names for i in range(weights[ord(k[0]) - 97])
            }
            expected = metric.score(
                {s: truth[k] for s, k in copies.items()},
                {s: records[k]["rows"] for s, k in copies.items()},
            )
            self.assertAlmostEqual(
                pair.weighted(packed, np.array(weights)), expected["ap"]
            )


@unittest.skipUnless(find_spec("torch"), "Field extra")
class ReplayTests(unittest.TestCase):
    def test_rejects_changed_decisions_and_prediction_files(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace

        from benchmarks.field32_operating import digest, lock, replay

        frame = SimpleNamespace(name="a", rows=[[5, 5, 20, 20, 1, 1, 0, 0]])
        row = {"name": "a", "size": [100, 100], "rows": [[5, 5, 25, 25, 0.6]]}
        with TemporaryDirectory() as d:
            root = Path(d)
            path = root / "predictions.jsonl"
            path.write_text(json.dumps(row))
            report = {
                "frames": ["a"],
                "settings": lock([(1, [0.6], [])]),
                "predictions_sha256": digest(path),
            }
            self.assertEqual(replay([frame], root, report), report["settings"])
            report["settings"]["f1"]["tp"] += 1
            with self.assertRaisesRegex(ValueError, "settings"):
                replay([frame], root, report)
            path.write_text(json.dumps(row) + "\n")
            with self.assertRaisesRegex(ValueError, "predictions"):
                replay([frame], root, report)
