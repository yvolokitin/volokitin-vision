"""Check the aggregate K10 tables without image data or a detector installation."""

import csv
import math
import unittest
from collections import Counter
from pathlib import Path

TABLE = Path(__file__).resolve().parents[1] / "docs" / "research" / "k10-results.csv"


class WindowResultsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with TABLE.open(encoding="utf-8", newline="") as f:
            cls.rows = list(csv.DictReader(f))

    def test_complete_pairs_and_nested_pilots(self):
        panels = {
            ("VisDrone-B", "full"): (4116, 164),
            ("SeaDronesSee", "full"): (297, 164),
            ("VisDrone-B", "pilot"): (256, 3),
            ("SeaDronesSee", "pilot"): (24, 3),
        }
        seen = Counter()
        for row in self.rows:
            panel = row["panel"], row["subset"]
            self.assertEqual(int(row["frames"]), panels[panel][0])
            setting = tuple(
                row[key] for key in ("policy", "side", "overlap", "k", "batch", "condition")
            )
            seen[panel, setting] += 1
        self.assertEqual(len(seen), sum(n for _, n in panels.values()))
        for (panel, setting), n in seen.items():
            self.assertEqual(n, 1)
            for dataset in ("VisDrone-B", "SeaDronesSee"):
                self.assertEqual(seen[(dataset, panel[1]), setting], 1)
                self.assertEqual(seen[(dataset, "full"), setting], 1)

    def test_hit_differences_errors_and_fixed_thresholds(self):
        thresholds = {}
        for r in self.rows:
            for suffix in ("", "_h20"):
                hits = "hits" + suffix
                self.assertEqual(
                    int(r["both_" + hits]) - int(r["base_" + hits]),
                    int(r["new" + suffix]) - int(r["lost" + suffix]),
                )
            for branch in ("base_", "both_"):
                group = tuple(r[k] for k in ("side", "overlap", "policy", "k", "batch"))
                cut = float(r[branch + "threshold"])
                self.assertEqual(thresholds.setdefault((group, branch), cut), cut)
                self.assertEqual(
                    int(r[branch + "fp"]),
                    sum(int(r[branch + "fp_" + e]) for e in ("duplicate", "background", "localization")),
                )
                ms = [float(r[branch + p + "_ms"]) for p in ("p50", "p95", "p99")]
                self.assertTrue(all(math.isfinite(x) and x > 0 for x in ms))
                self.assertEqual(ms, sorted(ms))

    def test_main_comparison(self):
        by_batch = {
            int(r["batch"]): r
            for r in self.rows
            if (r["panel"], r["subset"], r["condition"]) == ("VisDrone-B", "full", "clean")
            and (r["side"], r["overlap"], r["policy"], r["k"]) == ("640", "128", "density", "4")
        }
        self.assertEqual(set(by_batch), {1, 2, 4})
        for row in by_batch.values():
            self.assertEqual([int(row["both_" + k]) for k in ("hits_h20", "hits", "fp")],
                             [2492, 14492, 1354])
        main = by_batch[4]
        gain = (int(main["new_h20"]) - int(main["lost_h20"])) / int(main["gt_h20"])
        self.assertAlmostEqual(100 * gain, 3.064, places=3)
        self.assertGreaterEqual(int(main["both_hits"]), int(main["base_hits"]))
        self.assertLessEqual(int(main["both_fp"]) / int(main["frames"]), 0.50)
        self.assertLessEqual(float(main["both_p95_ms"]), 400)
        self.assertLess(float(main["both_p95_ms"]), float(by_batch[1]["both_p95_ms"]))
        self.assertEqual(int(main["both_fp_background"]) - int(main["base_fp_background"]), 101)
