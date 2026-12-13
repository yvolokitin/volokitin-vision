import csv
from itertools import combinations
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from vv import oracle03 as audit
from vv.prepare import windows


class CoverageTests(unittest.TestCase):
    def test_exact_against_full_enumeration(self):
        rng = np.random.default_rng(42)
        grid = windows(25, 17, 10, 6)
        for _ in range(25):
            boxes = [[x, y, min(w, 25-x), min(h, 17-y)]
                     for x, y, w, h in zip(rng.integers(25, size=17), rng.integers(17, size=17),
                                           rng.integers(1, 13, size=17), rng.integers(1, 9, size=17))]
            opts = audit._candidates(boxes, 25, 17, 10, 6)
            for k in (1, 2, 3):
                optimum = max(audit._covered(boxes, cells, 10) for cells in combinations(grid, k))
                found, upper, witness, _ = audit._solve(opts, k)
                self.assertEqual((found, upper), (optimum, optimum))
                self.assertEqual(audit._covered(boxes, witness, 10), found)
                self.assertLessEqual(len(witness), k)
                self.assertTrue(set(witness).issubset(grid))

    def test_entire_box_once_even_with_close_overlapping_windows(self):
        boxes = [[0, 0, 10, 10], [3, 5, 1, 1], [4, 0, 10.1, 2], [15, 7, 10, 10]]
        self.assertEqual(audit._covered(boxes, [(0, 0), (1, 0), (15, 7)], 10), 3)
        opts = audit._candidates(boxes, 25, 17, 10, 6)
        self.assertEqual(audit._solve(opts, 2)[:2], (3, 3))
        self.assertEqual(audit._solve({}, 3)[:2], (0, 0))

    def test_search_improves_greedy_and_certifies_incomplete_search(self):
        # Taking the four-box set first leaves two separate uncovered boxes.
        options = {0b001111: (0, 0), 0b010011: (1, 0), 0b101100: (2, 0)}
        self.assertEqual(audit._solve(options, 2, max_nodes=0)[:2], (5, 6))
        self.assertEqual(audit._solve(options, 2)[:2], (6, 6))

    def test_splits_fixed_vs_fallback_and_no_overwrite(self):
        heat = np.zeros((120, 68), np.float32)
        item = dict(id=14, file_name="00014.jpg", width=2160, height=3840,
                    split="validation", boxes=[[0, 0, 10, 12], [2100, 3800, 40, 35]])
        sources = [item, dict(item, id=15, file_name="00015.jpg", split="evaluation", boxes=[])]
        maps = {14: heat, 15: np.ones_like(heat)}
        with TemporaryDirectory() as tmp:
            target = Path(tmp) / "oracle"
            summary = audit.run(sources, maps, target)
            self.assertEqual(summary, json.loads((target / "summary.json").read_bytes()))
            with (target / "frames.csv").open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), 2*(len(audit.BUDGETS)+1))
            for row in rows:
                self.assertEqual(len(json.loads(row["selector_origins"])), int(row["windows"]))
                self.assertLessEqual(len(json.loads(row["oracle_origins"])), int(row["windows"]))
            valid, test = (summary["splits"][s] for s in ("validation", "evaluation"))
            self.assertEqual(valid["pilot02"]["selector_covered"], 2)
            self.assertEqual(valid["pilot02"]["fallback_frames"], 1)
            self.assertEqual(valid["pilot02"]["mean_windows"], 6)
            self.assertEqual(test["pilot02"]["fallback_frames"], 0)
            self.assertIsNone(test["pilot02"]["gap_pp"])
            for k in audit.BUDGETS:
                group = valid["fixed"][str(k)]
                self.assertEqual(group["mean_windows"], k)
                self.assertEqual(group["fallback_frames"], 0)
                self.assertEqual(group["oracle_coverage"], 1.)
            with self.assertRaises(FileExistsError):
                audit.run(sources, maps, target)
            with self.assertRaises(ValueError):
                audit.run([item, item], maps, target.parent / "duplicate")
            with self.assertRaises(ValueError):
                audit.run([dict(item, split="train")], maps, target.parent / "train")


if __name__ == "__main__":
    unittest.main()
