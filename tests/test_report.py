import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from vv import compare, report
from vv.prepare import windows


class AdaptiveReportTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(report, "thumbnail", return_value="jpeg"))
        manifest = self.root / "prepared/sample/manifest.json"
        manifest.parent.mkdir(parents=True)
        self.path = self.root / "comparisons/test/report.json"
        self.path.parent.mkdir(parents=True)
        sources, frames = [], []
        for i in [3, 5]:
            name = f"{i:05}.jpg"
            sources.append(dict(id=i, file_name=name, width=3840, height=2160, boxes=[[10, 10, 20, 20]]))
            grid = dict(tile=1024, origins=windows(3840, 2160, 1024, 832), calls=15, seconds=.4,
                        tp=1, xyxy_score=[[10, 10, 30, 30, .7]])
            dynamic = dict(tile=512, origins=[(10, 10), (525, 10), (1040, 10)], calls=1, seconds=.1,
                           tp=1, xyxy_score=[[10, 10, 30, 30, .9]])
            if i == 5:
                dynamic.update(tile=768, calls=2, seconds=.2, tp=0, xyxy_score=[])
            frames.append(dict(id=i, file_name=name, gt=1, grid=grid, dynamic=dynamic))
        manifest.write_text(json.dumps(dict(source_sha256="hash", sources=sources)))
        self.data = dict(dataset="sample", device="cpu", model="RFDETRSmall-COCO", threshold=.2,
                         source_sha256="hash", subset="holdout", tile=1024, stride=832, frames=frames,
                         summary=compare.summary(frames, ("grid", "dynamic")))
        self.path.write_text(json.dumps(self.data))

    def payload(self):
        html = report.build_adaptive(self.root, "test")
        return json.loads(html.split("const d=", 1)[1].split(";\n", 1)[0])

    def test_paired_report(self):
        payload = self.payload()
        self.assertNotIn("support", payload)
        self.assertEqual(payload["all"], [3, 5])
        self.assertEqual(payload["threshold"], .2)
        self.assertEqual(payload["frames"]["3"]["dynamic"]["detections"][0][-1], 0)
        self.assertEqual(payload["frames"]["5"]["dynamic"]["tile"], 768)
        self.assertEqual(payload["frames"]["5"]["dynamic"]["detections"], [])
        self.assertEqual(len(payload["frames"]["5"]["dynamic"]["origins"]), 3)
        grid, dynamic = payload["modes"]["all"]
        self.assertEqual(grid["calls"], 15)
        self.assertEqual(dynamic["calls"], 1.5)
        self.assertAlmostEqual(dynamic["seconds"], .15)

    def test_support_keeps_original_scores_only_for_dynamic(self):
        self.data.update(threshold=.25, support=dict(floor=.15, min_heat=.03))
        first, second = self.data["frames"]
        second["dynamic"].update(tp=1, xyxy_score=[[10, 10, 30, 30, .25], [0, 0, 2, 2, .16]])
        self.data["summary"] = compare.summary(self.data["frames"], ("grid", "dynamic"))
        self.path.write_text(json.dumps(self.data))
        payload = self.payload()
        self.assertEqual(payload["support"], self.data["support"])
        detections = payload["frames"]["5"]["dynamic"]["detections"]
        self.assertEqual([p[4:] for p in detections], [[.25, 0], [.16, -1]])
        for mode, score in (("grid", .25), ("dynamic", .15)):
            with self.subTest(mode=mode), patch.dict(first[mode], xyxy_score=[[10, 10, 30, 30, score]]):
                self.path.write_text(json.dumps(self.data))
                with self.assertRaisesRegex(ValueError, mode):
                    self.payload()
        self.data["support"] = None
        self.path.write_text(json.dumps(self.data))
        with self.assertRaisesRegex(ValueError, "dynamic"):
            self.payload()

    def test_same_support_on_grid(self):
        self.data.update(support_grid=True, support=dict(floor=.15, min_heat=.05))
        self.data["frames"][0]["grid"]["xyxy_score"][0][-1] = .17
        self.path.write_text(json.dumps(self.data))
        self.assertTrue(self.payload()["support_grid"])
        self.data["support"] = None
        self.path.write_text(json.dumps(self.data))
        with self.assertRaises(ValueError):
            self.payload()

    def test_invalid_support(self):
        for support in [False, {}, dict(floor=.15), dict(floor=-.1, min_heat=.03),
                        dict(floor=.2, min_heat=.03), dict(floor=.15, min_heat=1.1),
                        dict(floor=.15, min_heat=0), dict(floor=.15, min_heat="0.03")]:
            with self.subTest(support=support):
                self.path.write_text(json.dumps(dict(self.data, support=support)))
                with self.assertRaisesRegex(ValueError, "support"):
                    self.payload()

    def test_portrait_has_its_own_grid_and_viewbox(self):
        path = self.root / "prepared/sample/manifest.json"
        manifest = json.loads(path.read_bytes())
        manifest["sources"][0].update(width=2160, height=3840)
        path.write_text(json.dumps(manifest))
        self.data["frames"][0]["grid"]["origins"] = windows(2160, 3840, 1024, 832)
        self.path.write_text(json.dumps(self.data))
        frames = self.payload()["frames"]
        self.assertEqual((frames["3"]["width"], frames["3"]["height"]), (2160, 3840))
        self.assertEqual((frames["5"]["width"], frames["5"]["height"]), (3840, 2160))

    def test_revisit_windows(self):
        self.data.update(revisit=True)
        row = self.data["frames"][0]["dynamic"]
        row.update(calls=5, extra_xy_side=[[0, 0, 640], [320, 320, 640], [0, 0, 1536], [384, 0, 1536]])
        self.path.write_text(json.dumps(self.data))
        self.assertEqual(self.payload()["frames"]["3"]["dynamic"]["extra"], row["extra_xy_side"])
        row["extra_xy_side"][0][0] = 3600
        self.path.write_text(json.dumps(self.data))
        with self.assertRaises(ValueError):
            self.payload()

    def test_invalid_inputs(self):
        for target, key, wrong in [
                (self.data, "source_sha256", "other"),
                (self.data, "threshold", .8),
                (self.data["frames"][0], "gt", 2),
                (self.data["frames"][0]["grid"], "origins", [[0, 0]] * 15),
                (self.data["frames"][0]["dynamic"], "calls", 4),
                (self.data["summary"]["grid"], "tp", 42)]:
            with self.subTest(key=key), patch.dict(target, {key: wrong}):
                self.path.write_text(json.dumps(self.data))
                with self.assertRaises(ValueError):
                    report.build_adaptive(self.root, "test")

    def test_no_overwrite(self):
        self.enterContext(patch.object(report, "DATA", self.root))
        self.enterContext(patch("sys.argv", ["vv.report", "--adaptive", "test"]))
        with redirect_stdout(io.StringIO()):
            report.main()
        output = self.path.with_name("index.html")
        self.assertIn("<!doctype html>", output.read_text())
        output.write_text("keep")
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
            report.main()
        self.assertEqual(output.read_text(), "keep")
