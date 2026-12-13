import base64
import csv
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from vv import report04


class Pilot04ReportTests(unittest.TestCase):
    def write_csv(self, name, rows):
        with (self.run / name).open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)

    def setUp(self):
        self.run = Path(self.enterContext(TemporaryDirectory()))
        self.images = self.run / "images"
        self.images.mkdir()
        inputs = self.run / "inputs"
        inputs.mkdir()
        self.records = self.run / "records/evaluation"
        self.records.mkdir(parents=True)
        gt = [[20, 20, 20, 20], [90, 90, 30, 30]]
        car0, car1 = [20, 20, 40, 40, .9, 0], [90, 90, 120, 120, .85, 1]
        sources, old = [], []
        for i, size in [(1, (640, 360)), (2, (360, 640))]:
            frame = dict(id=i, file_name=f"{i:05}.jpg", width=size[0], height=size[1],
                         group="A</script>" if i == 1 else "B", boxes=gt)
            sources.append(frame)
            Image.new("RGB", size).save(self.images / frame["file_name"])
            grid = dict(tile=1024, detections=[car0, car1])
            pilot = dict(tile=1536 if i == 1 else 1088, detections=[car0], misses={"1": "filter"})
            old.append(dict(frame, results=dict(grid=grid, pilot02=pilot)))
        (inputs / "frames.json").write_text(json.dumps(dict(evaluation=sources, pilot01=sources)))
        (inputs / "frozen25.json").write_text(json.dumps(dict(frames=old)))
        self.write_csv("inputs/frozen25-misses.csv", [
            dict(id=i, gt_index=1, method="pilot02", reason="filter", detail="support")
            for i in (1, 2)])
        self.summary = []
        for method, batch in report04.MODES["evaluation"]:
            tp = 4 if method == "grid" else 2
            batches = [1, 1, 1] if batch == 1 else [3]
            self.summary.append(dict(cohort="evaluation", method=method, batch=batch, frames=2, gt=4,
                                     tp=tp, fp=2, fn=4-tp, precision=tp/(tp+2), recall=tp/4,
                                     mean_ms=15, median_ms=15, p95_ms=19.5, fps=1000/15, windows=3,
                                     calls=len(batches), speedup=1., delta_precision_pp=100*(tp/(tp+2)-4/6),
                                     delta_recall_pp=100*(tp-4)/4, meets_goal=False,
                                     repeat_output_changed=0))
            for src in sources:
                i = src["id"]
                found = [car0, car1] if method == "grid" else [car1 if method == "pilot04" and i == 1 else car0]
                fp = [60, 60, 80, 80, .40000001 if batch == 8 else .4, -1]
                for rep in (1, 2, 3):
                    row = dict(id=i, method=method, batch=batch, repeat=rep, group=src["group"],
                               branch="weak" if i == 1 else "strong", cohort="evaluation", ms=10*i+rep-2,
                               tile=128, origins=[[0, 0], [60, 60], [90, 90]], windows=3,
                               calls=len(batches), batches=batches, detections=[*found, fp], tp=len(found),
                               fp=1, fn=2-len(found))
                    (self.records / f"{i}-{method}-{batch}-{rep}.json").write_text(json.dumps(row))
        self.write_csv("summary.csv", self.summary)
        self.write_csv("misses.csv", [dict(cohort="evaluation", id=1, method="pilot04", batch=1,
                                           repeat=1, gt_index=0, reason="filter", detail="nms")])

    def test_self_contained_first_repeat_and_fixed_reference(self):
        out = report04.build(self.run, self.images)
        html = out.read_text()
        self.assertEqual(html.count("</script>"), 1)
        self.assertEqual(html.count("data:image/"), 2)
        self.assertNotIn("<script src=", html)
        self.assertNotIn("/*DATA*/", html)
        data = json.loads(html.split("const d=", 1)[1].split(";\n", 1)[0])
        self.assertEqual(len(data["summary"]["evaluation"]), 14)
        weak, strong = data["frames"]
        self.assertEqual(weak["group"], "A</script>")
        self.assertEqual(weak["marks"], {"1": "support"})
        self.assertEqual(strong["marks"], {})
        self.assertEqual(weak["results"]["pilot02:1"]["det"][0][-1], 0)
        changed = weak["results"]["pilot04:1"]
        self.assertEqual(changed["det"][0][-1], 1)
        self.assertEqual(changed["diag"], {"0": "nms"})
        self.assertEqual(changed["ms"], 10)
        self.assertEqual(weak["results"]["pilot04:8"]["det"], changed["det"])
        self.assertTrue(weak["results"]["pilot04:8"]["fpChanged"])
        for f in (weak, strong):
            photo = base64.b64decode(f["photo"].split(",", 1)[1])
            with Image.open(BytesIO(photo)) as image:
                self.assertEqual(image.size, (f["w"], f["h"]))
        with self.assertRaises(FileExistsError):
            report04.build(self.run, self.images)

    def test_partial_modes_are_explicit(self):
        row = dict(self.summary[3], speedup="", meets_goal="", delta_precision_pp="", delta_recall_pp="")
        self.write_csv("summary.csv", [row])
        (self.run / "misses.csv").unlink()
        data = report04._payload(self.run, self.images)
        self.assertIn("pilot04:8", data["missing"]["evaluation"])
        self.assertEqual(len(data["missing"]["pilot01"]), 10)
        self.assertIsNone(data["summary"]["evaluation"]["pilot02:1"]["goal"])
        self.assertEqual(list(data["frames"][0]["results"]), ["pilot02:1"])

    def test_invalid_pair_or_aggregate_fails_before_output(self):
        path = self.records / "1-pilot04-1-1.json"
        row = json.loads(path.read_bytes())
        for field, value in [("branch", "strong"), ("tp", 42), ("batches", [3]),
                             ("detections", [row["detections"][0]] * 2), ("ms", 100)]:
            path.write_text(json.dumps(dict(row, **{field: value})))
            with self.subTest(field=field), self.assertRaises(ValueError):
                report04.build(self.run, self.images)
            self.assertFalse((self.run / "index.html").exists())
        path.unlink()
        with self.assertRaisesRegex(ValueError, "Incomplete timing"):
            report04.build(self.run, self.images)

    def test_misaligned_reference_fails(self):
        path = self.run / "inputs/frozen25.json"
        old = json.loads(path.read_bytes())
        old["frames"][0]["boxes"].reverse()
        path.write_text(json.dumps(old))
        with self.assertRaisesRegex(ValueError, "Misaligned reference"):
            report04.build(self.run, self.images)
