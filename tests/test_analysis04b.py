"""Small offline fixtures for the Pilot 04b public tables."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from vv import analysis04b as analysis


def one(rows, **fields):
    item, = (r for r in rows if all(r[k] == v for k,v in fields.items()))
    return item


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))


def pred(index, score=.8, x=None):
    if x is None:
        x = index*30
    return [x, 0, x+10, 10, score, index]


class Analysis04bTests(unittest.TestCase):
    def setUp(self):
        self.run = Path(self.enterContext(TemporaryDirectory()))
        self.historic = self.run / "old"
        cfg = dict(repeats=3, quality_repeat=1, comparison_base=["main", "grid", 8],
                   series=dict(main=[["grid",8],["six_support",8],["pilot04",8],["grid",15]],
                               edge=[["six_support",8],["six_support_edge",8]],
                               thread=[["six_support",8],["six_support_thread",8]]),
                   validation_selection=[99], selection_candidates=dict(grid=[8,15], six_support=[8],pilot04=[8]))
        save(self.run / "config.json", cfg)
        sources = [dict(id=i, group=group, boxes=[[j*30,0,10,10] for j in range(4 if i == 0 else 1)])
                   for i,group in enumerate("ABCD")]
        save(self.run / "inputs/frames.json", dict(evaluation=sources,validation=[dict(sources[1],id=99)]))
        save(self.run / "selection.json", dict(validation_ids=[99], selected=dict(grid=15,six_support=8,pilot04=8),
              mean_ms={"grid":{"8":9999,"15":7777},"six_support":{"8":9999},"pilot04":{"8":9999}}))
        for series, modes in cfg["series"].items():
            for pos, (method,batch) in enumerate(modes):
                for i, frame in enumerate(sources):
                    for rep in [1,2,3]:
                        if method == "grid":
                            det = [pred(0),pred(2),pred(3),pred(-1,x=100)] if not i else [pred(0)]
                            ms = ([20,10,10,20] if batch == 8 else [16,8,8,12])[i]
                        elif method == "pilot04":
                            det = [pred(0),pred(1),pred(-1,x=100)] if not i else [pred(0)]
                            if i == 1 and rep == 2:
                                det = []
                            ms = [10,8,8,6][i]
                        else:
                            det = [pred(0),pred(1,.2),pred(-1,.19,31),pred(-1,.18,100)] if not i else [pred(0)]
                            if method.endswith("_edge") and not i:
                                det = [pred(0),pred(1,.19,31)]
                            ms = [8,6,6,4][i] if series == "main" else 4 if series == "edge" else 3
                        n = 15 if method == "grid" else 6
                        chunks = [8,7] if batch == 8 and n == 15 else [n]
                        tp = sum(d[5] >= 0 for d in det)
                        obs = dict(id=i,group=frame["group"],series=series,method=method,batch=batch,
                            repeat=rep,position=pos,ms=ms + rep - 2,windows=n,calls=len(chunks),batches=chunks,
                            tile=1024 if n == 15 else 1408,origins=[[x,0] for x in range(n)], detections=det,
                            tp=tp, fp=len(det)-tp,fn=len(frame["boxes"])-tp)
                        save(self.path(series,method,batch,i,rep), obs)
                        if series == "main" and method in ("grid","pilot04") and batch == 8:
                            save(self.historic / "records/evaluation" / self.path(series,method,batch,i,rep).name,
                                 dict(obs, ms=999))
        for method,batch in cfg["series"]["main"]:
            for rep in [1,2,3]:
                valid = analysis.read(self.path("main",method,batch,1,rep))
                save(self.path("validation",method,batch,99,rep),
                     dict(valid,series="validation",id=99,ms=7777 if batch == 15 else 9999))

    def path(self, series, method, batch, i, r):
        return self.run / "records" / series / f"{i:05}-{method}-b{batch}-r{r}.json"

    def run_tables(self):
        return analysis.analyze(self.run, self.historic)

    def test_micro_means_independent_series_and_locked_reference(self):
        tables = self.run_tables()
        self.assertEqual(len(tables["summary"]), 8)
        self.assertEqual(len(tables["timings"]), 8*4*3)
        self.assertEqual(len(tables["validation_timings"]), 12)
        self.assertEqual(len(tables["frames"]), 8*4)
        row = one(tables["summary"], series="main", method="six_support")
        self.assertEqual((row["gt"],row["tp"],row["fp"],row["fn"]), (7,5,2,2))
        self.assertEqual(row["precision"], 5/7)
        self.assertEqual(row["mean_ms"], 6)
        self.assertEqual(row["median_ms"], 6)
        self.assertAlmostEqual(row["p95_ms"], 7.7)
        self.assertEqual(row["fps"], 1000/6)
        self.assertEqual((row["speedup"], row["frames_2x"]), (15/6,2))
        edge = one(tables["summary"], series="edge", method="six_support")
        self.assertEqual((edge["mean_ms"],edge["speedup"],edge["frames_2x"]), (4,15/4,4))
        chosen = one(tables["selected"], method="six_support")
        self.assertEqual((chosen["grid_batch"],chosen["speedup"]), (15,11/6))
        self.assertEqual(chosen["frames_2x"], row["frames_2x_grid15"])
        grid = one(tables["summary"],method="grid",batch=8)
        self.assertEqual((grid["windows"],grid["calls"],grid["total_calls"]), (15,2,8))
        self.assertEqual(one(tables["summary"],method="grid",batch=15)["calls"], 1)
        self.assertEqual(one(tables["frames"],method="grid",batch=8,id=1)["batches"], "[8,7]")
        self.assertEqual(one(tables["summary"],method="pilot04")["tp"], 5)
        self.assertEqual(one(tables["repeats"],method="pilot04",repeat=2)["tp"], 4)

    def test_group_complements_recompute_micro_quality_and_speedup(self):
        tables = self.run_tables()
        self.assertEqual(len(tables["groups"]), 8*8)
        group = dict(series="main", method="six_support", group="A")
        here = one(tables["groups"], **group, scope="group")
        there = one(tables["groups"], **group, scope="leave_one_out")
        self.assertEqual((here["gt"], here["precision"], here["speedup"]), (4,.5,20/8))
        self.assertEqual((there["gt"], there["precision"]), (3,1))
        self.assertAlmostEqual(there["speedup"], 40/16)
        self.assertEqual((there["frames_2x"],there["frames_2x_grid15"]), (1,1))

    def test_pair_direction_ids_and_same_series_controls(self):
        tables = self.run_tables()
        base = dict(base_series="main",base="grid",base_batch=15,series="main",method="pilot04")
        row = one(tables["paired"], **base,scope="all")
        self.assertEqual((row["gained"], row["lost"], row["both"], row["neither"]), (1,2,4,0))
        self.assertEqual(row["speedup"], 11/8)
        self.assertEqual(one(tables["transitions"], **base,id=0,gt_index=1)["change"], "gained")
        self.assertEqual(one(tables["transitions"], **base,id=0,gt_index=3)["change"], "lost")
        edge = one(tables["paired"], base_series="edge",method="six_support_edge",scope="all")
        self.assertEqual((edge["speedup"],edge["delta_tp"],edge["delta_fp"]), (1,0,-2))
        removal = one(tables["edge_impact"],scope="all",repeat=1)
        self.assertEqual((removal["removed_tp"],removal["removed_fp"],removal["fp_to_tp"]), (1,1,1))
        self.assertFalse(removal["nonweak_removed"] or removal["not_subsequence"])
        self.assertEqual(analysis.removal(dict(detections=[]),dict(detections=[pred(0)]))["not_subsequence"],1)

    def test_exact_consistency_checks_include_matching_pilot04_rows(self):
        path = self.path("thread","six_support_thread",8,3,2)
        sample = analysis.read(path)
        sample["detections"][0][4] += .00001
        save(path,sample)
        tables = self.run_tables()
        updates = tables["consistency"]
        self.assertEqual(one(updates,check="batch",method="grid",repeat=1)["output_changed"], 0)
        self.assertEqual(one(updates,check="pilot04",method="pilot04",repeat=1)["output_changed"], 0)
        self.assertEqual(one(updates,check="repeat",method="pilot04",repeat=2)["lost"], 1)
        thread = one(updates,check="thread",repeat=2)
        self.assertEqual((thread["output_changed"],thread["outside_atol"]), (1,0))
        self.assertEqual(one(updates,check="control",base_series="edge",series="thread",repeat=1)["gt_set_changed"],0)

    def test_partial_modes_remain_in_raw_logs_without_imputation(self):
        self.path("main","grid",15,0,2).unlink()
        tables = self.run_tables()
        self.assertEqual(len(tables["timings"]), 8*4*3-1)
        self.assertEqual(len(tables["summary"]), 7)
        self.assertEqual(one(tables["partial"],batch=15)["records"],11)
        self.assertFalse(tables["selected"])
        with (self.run / "summary.csv").open() as f:
            self.assertTrue(all(r["frames_2x_grid15"] == "" for r in csv.DictReader(f)))

    def test_refuse_a_selection_not_supported_by_validation(self):
        path = self.run / "selection.json"
        lock = analysis.read(path)
        lock["selected"]["grid"] = 8
        save(path,lock)
        with self.assertRaisesRegex(ValueError, "validation selection"):
            self.run_tables()

    def test_reject_duplicate_observation_or_padded_tail(self):
        path = self.path("main","grid",8,1,1)
        row = analysis.read(path)
        second = path.with_name("duplicate.json")
        save(second,row)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.run_tables()
        second.unlink()
        save(path,dict(row,batches=[8,8]))
        with self.assertRaisesRegex(ValueError, "batch accounting"):
            self.run_tables()


if __name__ == "__main__":
    unittest.main()
