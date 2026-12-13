"""Small synthetic checks for the independent Pilot 04 CSV verifier."""
import unittest

from tools.verify04 import consistency_tables, historical_tables, reason_table, snapshot


def detection(ids, weak=True, fp=0):
    # Every GT index has a distinct location. Extra FPs are far from all GT.
    rows = [[10*j, 0, 10*j+5, 5, .9, j] for j in sorted(ids)]
    rows += [[100+10*j, 0, 105+10*j, 5, .3, -1] for j in range(fp)]
    meta = dict(tile=1536 if weak else 1088, origins=[[0, 0]], branch="weak" if weak else "strong",
                group="A" if weak else "B", fn=5-len(ids), fp=fp, detections=rows)
    return snapshot(meta, frozenset(ids))


class DiagnosticChecks(unittest.TestCase):
    def setUp(self):
        self.ref = {i: {"group": group, "boxes": [None]*5} for i, group in [(7, "A"), (8, "B")]}
        self.old = {("grid", 7): detection([0, 1, 3]), ("pilot02", 7): detection([2, 3], fp=1),
                    ("grid", 8): detection([0, 2], False), ("pilot02", 8): detection([2], False)}
        self.frozen = {(7, 0): ("filter", "support"), (7, 1): ("threshold", "below_floor")}
        self.mode = ("evaluation", "pilot04", 1)
        self.data = {(i, r): (detection([0, 3, 4], fp=2) if i == 7 else detection([2], False))
                     for i in self.ref for r in (1, 2, 3)}

    def test_signed_changes_and_empty_group(self):
        history, recovered = historical_tables(self.ref, self.old, {self.mode: self.data}, self.frozen)
        self.assertEqual(history["all", "all"]["grid_only"], 3)
        self.assertEqual(history["all", "strong"]["threshold"], "")
        self.assertEqual(history["all", "weak"]["support"], 1)
        self.assertEqual(recovered[self.mode, "B"]["weak_frames"], 0)
        row = recovered[self.mode, "A"]
        for field in ("recovered89", "support", "filter", "other_gains_vs_frozen02",
                      "lost_vs_frozen02", "delta_fp_vs_frozen02"):
            self.assertEqual(row[field], 1, field)
        self.assertEqual(row["threshold"], 0)

    def test_reasons_include_unresolved_and_filter_details(self):
        causes = {(self.mode, i, j): ("unresolved", "replay_mismatch") for i in self.ref
                  for j in set(range(5)) - self.data[i, 1].found}
        causes[self.mode, 7, 1] = ("filter", "nms")
        result = reason_table({self.mode: self.data}, self.frozen, causes)
        row = result[self.mode, "all", "weak", "frozen89"]
        self.assertEqual((row["observations"], row["missed"], row["filter"], row["nms"]), (2, 1, 1, 1))
        pooled = result[self.mode, "all", "all", "all"]
        self.assertEqual((pooled["observations"], pooled["missed"], pooled["unknown"]), (10, 6, 5))
        self.assertNotIn((self.mode, "B", "strong", "frozen89"), result)

    def test_equal_totals_do_not_hide_swapped_ids(self):
        other = ("evaluation", "pilot04", 8)
        batched = dict(self.data)
        batched[7, 2] = detection([1, 3, 4], fp=2)
        totals, changes = consistency_tables({self.mode: self.data, other: batched}, self.old)
        for kind in ("batch", "repeat"):
            key = other, 2, kind
            summary = totals[key]
            self.assertEqual((summary["delta_tp"], summary["gained"], summary["lost"]), (0, 1, 1))
            self.assertEqual(changes[key, 7]["gained_ids"], [1])
            self.assertEqual(changes[key, 7]["lost_ids"], [0])
        self.assertEqual(totals[other, 1, "batch"]["output_changed"], 0)


class ValidationKeys(unittest.TestCase):
    def test_schedule_key_and_duplicate(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from tools.verify04 import check_validation

        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / 'validation').mkdir()
            (run / 'config.json').write_text(json.dumps(dict(validation_selection=[2])))
            from tools.verify04 import FULL
            lock = dict(validation_ids=[2], selected={m: 8 for m in FULL},
                        mean_ms={m: {"1": 10., "8": 5.} for m in FULL})
            (run / 'selection.json').write_text(json.dumps(lock))
            for m in FULL:
                for b in (1, 8):
                    for r in (1, 2, 3):
                        row = dict(method=m, batch=b, repeat=r, id=2, cohort='validation',
                                   tile=1024, ms=10. if b == 1 else 5.)
                        (run/'validation'/f"{m}-{b}-{r}.json").write_text(json.dumps(row))
            report = {}
            with patch("tools.verify04.observation"):
                check_validation(run, {"validation": {2: {}}}, report, True)
                self.assertEqual(report["validation_selected"], lock["selected"])
                (run/'validation'/'copy.json').write_text(json.dumps(row))
                with self.assertRaisesRegex(ValueError, "validation mode"):
                    check_validation(run, {"validation": {2: {}}}, {}, True)
