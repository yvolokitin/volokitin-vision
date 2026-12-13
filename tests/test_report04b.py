import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from vv import report04b


class Report04bTests(unittest.TestCase):
    def write(self, name, rows):
        with (self.run / name).open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)

    def setUp(self):
        self.run = Path(self.enterContext(TemporaryDirectory(dir=Path(__file__).parent)))
        self.summary, self.groups = [], []
        for series, method, batch, ms in [
            ("main", "grid", 8, 200), ("main", "grid", 15, 180),
            ("main", "six_support", 8, 95), ("main", "pilot04", 8, 90),
            ("edge", "six_support", 8, 96), ("edge", "six_support_edge", 8, 97),
            ("thread", "six_support", 8, 98), ("thread", "six_support_thread", 8, 88),
        ]:
            for scope, group, n in [("all", "", 2), ("group", "A</script>", 1), ("group", "B", 1),
                                    ("leave_one_out", "A</script>", 1), ("leave_one_out", "B", 1)]:
                windows = 15 if method == "grid" else 6
                calls = (windows+batch-1)//batch
                row = dict(series=series, method=method, batch=batch, frames=n, gt=4*n, tp=3*n, fp=n, fn=n,
                           precision=.75, recall=.75, mean_ms=ms, median_ms=ms, p95_ms=ms, fps=1000/ms,
                           windows=windows, calls=calls, total_windows=windows*n, total_calls=calls*n,
                           frames_2x=n if 2*ms <= 200 else 0, frames_2x_grid15=n if 2*ms <= 180 else 0)
                if scope == "all":
                    self.summary.append(row)
                else:
                    self.groups.append(dict(row, scope=scope, group=group))
        self.write("summary.csv", self.summary)
        self.write("groups.csv", self.groups)

    def test_self_contained_distinct_remeasurements_and_bases(self):
        output = report04b.build(self.run)
        html = output.read_text()
        self.assertEqual(html.count("</script>"), 1)
        self.assertNotIn("<script src=", html)
        self.assertNotIn("<img", html)
        slices = json.loads(html.split("const slices=", 1)[1].split(";\n", 1)[0])
        self.assertEqual([s["scope"] for s in slices], ["all", "group", "group", "leave_one_out", "leave_one_out"])
        self.assertEqual(slices[-2]["group"], "A</script>")
        modes = slices[0]["modes"]
        self.assertEqual([modes[k+":six_support:8"]["mean_ms"] for k in ("main", "edge", "thread")], [95, 96, 98])
        self.assertEqual(modes["main:six_support:8"]["frames_2x"], 2)
        self.assertEqual(modes["main:six_support:8"]["frames_2x_grid15"], 0)
        with self.assertRaises(FileExistsError):
            report04b.build(self.run)

    def test_bad_complement_or_duplicate_fails_before_output(self):
        for bad in [self.groups + [self.groups[0]], self.groups[:-1],
                    [*self.groups[:-1], dict(self.groups[-1], total_calls=42)]]:
            self.write("groups.csv", bad)
            with self.assertRaises(ValueError):
                report04b.build(self.run)
            self.assertFalse((self.run / "index.html").exists())

    def test_missing_grid15_stays_missing(self):
        for name, rows in [("summary.csv", self.summary), ("groups.csv", self.groups)]:
            self.write(name, [dict(r, frames_2x_grid15="") for r in rows if r["batch"] != 15])
        data = report04b._payload(self.run)
        self.assertNotIn("main:grid:15", data[0]["modes"])
        self.assertIsNone(data[0]["modes"]["main:six_support:8"]["frames_2x_grid15"])
