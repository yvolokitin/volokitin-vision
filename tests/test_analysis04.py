"""Small offline records with equal TP but different matched GT and FP boxes."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from vv import analysis04 as analysis


def one(rows, **fields):
    result, = [r for r in rows if all(r[k] == v for k, v in fields.items())]
    return result


def detect(ids, fp=()):
    return ([[20*j, 0, 20*j+10, 10, .8, j] for j in ids] +
            [[x, 30, x+10, 40, .4, -1] for x in fp])


class AggregationTests(unittest.TestCase):
    def setUp(self):
        self.run = Path(self.enterContext(TemporaryDirectory()))
        self.folder = self.run / "records/evaluation"
        self.folder.mkdir(parents=True)
        inputs = self.run / "inputs"
        inputs.mkdir()
        sources = [dict(id=i, group=group, boxes=[[j*20,0,10,10] for j in range(n)])
                   for i, group, n in [(7, "A", 5), (9, "B", 1)]]
        (inputs / "frames.json").write_text(json.dumps(dict(evaluation=sources, pilot01=[])))
        self.orig = {}
        frames = []
        for src in sources:
            weak = src["id"] == 7
            grid = dict(tile=1024, origins=[[0,0]], detections=detect([0,1,3] if weak else [0]))
            pilot = dict(tile=1536 if weak else 1088, origins=[[0,0]],
                         detections=detect([2,3], [40]) if weak else detect([0]))
            self.orig[src["id"]] = dict(grid=grid, pilot02=pilot)
            frames.append(dict(src, results=self.orig[src["id"]]))
        (inputs / "frozen25.json").write_text(json.dumps(dict(frames=frames)))
        (inputs / "frozen25-misses.csv").write_text(
            "id,method,gt_index,x,y,w,h,reason,detail\n"
            "7,pilot02,0,0,0,10,10,filter,support\n"
            "7,pilot02,1,20,0,10,10,threshold,below_floor\n"
            "7,pilot02,4,80,0,10,10,detector,no_raw_iou50\n")
        for r in analysis.REPEATS:
            for i in [9,7]:
                self.record(i, "grid", 1, r, ([2,20,8] if i == 7 else [9,9,24])[r-1])
                self.record(i, "pilot02", 1, r, 8)
                for b in [1,8]:
                    self.record(i, "pilot04", b, r, r+3 if i == 7 else r)

    def record(self, i, method, batch, rep, ms):
        weak = i == 7
        out = self.orig[i]["grid" if method == "grid" else "pilot02"]
        if method == "pilot04" and weak:
            # At B=8 two FP remain, but only one overlaps the B=1 FPs.
            ids = [0,3,4] if batch == 1 else [1,3,4]
            fp = [41,80] if batch == 1 else [42,100]
            if rep == 2 and batch == 1:
                ids, fp = [1,3], [40]
            out = dict(tile=1408, origins=[[0,0],[20,0],[40,0]], detections=detect(ids, fp))
        tp = sum(d[-1] >= 0 for d in out["detections"])
        n = len(out["origins"])
        sizes = [1]*n if batch == 1 else [n]
        row = dict(out, cohort="evaluation", method=method, batch=batch, id=i, repeat=rep,
                   position=0, group="A" if weak else "B", branch="weak" if weak else "strong",
                   ms=ms, windows=n, calls=len(sizes), batches=sizes,
                   tp=tp, fp=len(out["detections"])-tp, fn=(5 if weak else 1)-tp)
        (self.folder / f"{method}-{batch}-{rep}-{i}.json").write_text(json.dumps(row))

    def test_micro_quality_per_frame_means_and_tail(self):
        tables = analysis.analyze(self.run)
        row = one(tables["summary"], method="pilot04", batch=1)
        self.assertEqual((row["frames"], row["gt"], row["tp"], row["fp"], row["fn"]), (2,6,4,2,2))
        self.assertEqual((row["precision"], row["recall"]), (4/6, 4/6))
        self.assertEqual(row["mean_ms"], 3.5)
        self.assertEqual(row["median_ms"], 3.5)
        self.assertAlmostEqual(row["p95_ms"], 4.85)
        self.assertEqual(row["fps"], 1000/3.5)
        self.assertEqual(row["speedup"], 12/3.5)
        self.assertFalse(row["meets_goal"])
        self.assertEqual(row["repeat_gt_changed"], 1)
        self.assertEqual(one(tables["repeats"], method="pilot04", batch=1, repeat=2)["tp"], 3)
        batched = one(tables["summary"], method="pilot04", batch=8)
        self.assertEqual((batched["windows"], batched["calls"]), (2,1))
        self.assertIsNone(batched["speedup"])
        self.assertIsNone(batched["meets_goal"])
        self.assertEqual(one(tables["timings"], method="pilot04", batch=8, id=7, repeat=1)["batches"], "[3]")
        with (self.run / "summary.csv").open() as f:
            self.assertEqual(one(csv.DictReader(f), method="pilot04", batch="8")["speedup"], "")

    def test_frozen_id_recovery_and_other_transitions(self):
        tables = analysis.analyze(self.run)
        old = one(tables["frozen25"], group="all", branch="weak")
        self.assertEqual((old["grid_only"], old["pilot02_only"], old["filter"], old["support"]), (2,1,1,1))
        restored = one(tables["recovery"], method="pilot04", batch=1, group="all")
        self.assertEqual((restored["original89"], restored["recovered89"], restored["support"]), (2,1,1))
        self.assertEqual((restored["other_gains_vs_frozen02"], restored["lost_vs_frozen02"]), (1,1))
        self.assertEqual(one(tables["recovery"], method="pilot04", batch=1, group="B")["weak_frames"], 0)
        pair = dict(method="pilot04", base="pilot02", batch=1)
        weak = one(tables["paired"], **pair, group="A", branch="weak")
        self.assertEqual((weak["both"], weak["gained"], weak["lost"], weak["neither"]), (1,2,1,1))
        self.assertEqual((weak["delta_tp"], weak["delta_fp"], weak["fp_added"], weak["fp_removed"]), (1,1,1,0))
        self.assertEqual(one(tables["transitions"], **pair, gt_index=2)["change"], "lost")
        self.assertFalse(one(tables["transitions"], **pair, gt_index=4)["frozen89"])
        strong = one(tables["paired"], **pair, group="all", branch="strong")
        self.assertFalse(strong["plan_changed"] or strong["output_changed"])

    def test_repeat_and_batch_changes_even_when_totals_identical(self):
        tables = analysis.analyze(self.run)
        batch = one(tables["consistency"], method="pilot04", check="batch", repeat=1)
        self.assertEqual((batch["delta_tp"], batch["delta_fp"]), (0,0))
        self.assertEqual((batch["gained"], batch["lost"], batch["fp_added"], batch["fp_removed"]), (1,1,1,1))
        mismatch = one(tables["consistency_changes"], method="pilot04", check="batch", repeat=1)
        self.assertEqual((mismatch["lost_ids"], mismatch["gained_ids"]), ("[0]", "[1]"))
        rep = one(tables["consistency"], method="pilot04", batch=1, check="repeat", repeat=2)
        self.assertEqual((rep["delta_tp"], rep["delta_fp"]), (-1,-1))

    def test_partial_modes_are_not_silently_compared(self):
        (self.folder / "grid-1-2-9.json").unlink()
        tables = analysis.analyze(self.run)
        self.assertFalse(any(r["method"] == "grid" for r in tables["summary"]))
        self.assertEqual(one(tables["partial"], cohort="evaluation", method="grid", batch=1)["records"], 5)
        self.assertEqual(len(tables["timings"]), 23)
        self.assertIsNone(one(tables["summary"], method="pilot02")["speedup"])

    def test_fail_closed_on_invalid_or_duplicate_record(self):
        path = self.folder / "grid-1-2-9.json"
        extra = self.folder / "duplicate.json"
        extra.write_bytes(path.read_bytes())
        with self.assertRaisesRegex(ValueError, "duplicate"):
            analysis.analyze(self.run)
        extra.unlink()
        row = json.loads(path.read_bytes())
        row["batches"] = [2]
        path.write_text(json.dumps(row))
        with self.assertRaisesRegex(ValueError, "batch accounting"):
            analysis.analyze(self.run)
        with self.assertRaisesRegex(ValueError, "one-to-one"):
            analysis.attach_matches(dict(id=1, detections=detect([0,0])), 2)

    def test_use_only_locked_batches_for_supplement(self):
        ids = list(range(100,112))
        source = self.run / "inputs/frames.json"
        data = json.loads(source.read_text())
        data["validation"] = [dict(id=i) for i in ids]
        source.write_text(json.dumps(data))
        (self.run / "config.json").write_text(json.dumps(dict(validation_selection=ids)))
        choice = dict.fromkeys(analysis.METHODS, 1)
        choice["pilot04"] = 8
        path = self.run / "selection.json"
        path.write_text(json.dumps(dict(selected=choice, validation_ids=ids)))
        tables = analysis.analyze(self.run)
        row = one(tables["selected"], method="pilot04")
        self.assertEqual((row["grid_batch"], row["batch"], row["speedup"]), (1,8,12/3.5))
        self.assertIsNone(one(tables["summary"], method="pilot04", batch=8)["speedup"])
        path.write_text(json.dumps(dict(selected={}, validation_ids=ids)))
        self.assertFalse(analysis.analyze(self.run)["selected"])

    def test_current_reasons_keep_reference_and_missing_audit_distinct(self):
        (self.run / "misses.csv").write_text(
            "cohort,method,batch,id,repeat,gt_index,reason,detail\n"
            "evaluation,pilot04,1,7,1,1,filter,seam\n"
            "evaluation,pilot04,1,7,2,1,detector,no_raw_iou50\n"
            "evaluation,pilot02,1,7,1,0,filter,support\n")
        tables = analysis.analyze(self.run)
        key = dict(method="pilot04", batch=1)
        old = one(tables["recovery89"], **key, id=7, gt_index=1)
        self.assertEqual((old["reason"], old["current_detail"]), ("threshold", "seam"))
        weak = dict(key, branch="weak", group="A")
        unresolved = one(tables["reasons"], **weak, scope="frozen89")
        self.assertEqual((unresolved["missed"], unresolved["seam"]), (1,1))
        self.assertEqual(one(tables["reasons"], **weak, scope="all")["unknown"], 1)
        gained = one(tables["transitions"], **key, base="pilot02", id=7, gt_index=0)
        self.assertEqual((gained["miss_method"], gained["detail"]), ("pilot02", "support"))

    def test_inclusive_thresholds(self):
        reference = dict(analysis.counts(100,100,0), mean_ms=10)
        boundary = dict(analysis.counts(98,102,2), mean_ms=5)
        self.assertTrue(analysis.relative(boundary, reference)["meets_goal"])
        self.assertFalse(analysis.relative(dict(boundary, mean_ms=5.001), reference)["meets_goal"])
        self.assertFalse(analysis.relative(dict(analysis.counts(98,103,2), mean_ms=5), reference)["meets_goal"])
        self.assertFalse(analysis.relative(dict(analysis.counts(97,97,3), mean_ms=5), reference)["meets_goal"])


if __name__ == "__main__":
    unittest.main()
