import base64
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from vv import report03


class Pilot03ReportTests(unittest.TestCase):
    def setUp(self):
        self.run = Path(self.enterContext(TemporaryDirectory()))
        self.images = self.run / "images"
        self.images.mkdir()
        (self.run / "heat").mkdir()
        frames = []
        for i, size in [(1, (640, 360)), (2, (360, 640))]:
            w, h = size
            name = f"{i:05}.jpg"
            Image.new("RGB", size).save(self.images / name)
            heat = np.zeros((h // 20, w // 20), dtype=np.float32)
            heat[1, 1] = 1
            np.savez(self.run / "heat" / f"{i:05}.npz", v1=heat, v2=heat * .5)
            predictions = dict(tile=256, origins=[[0, 0]], seconds=.1,
                               detections=[[20, 20, 50, 50, .8, 0], [60, 60, 90, 90, .7, -1]],
                               misses={"1": "outside" if i == 1 else "threshold"})
            frames.append(dict(id=i, file_name=name, width=w, height=h, group="A",
                               boxes=[[20, 20, 30, 30], [260, 260, 30, 30]],
                               results=dict(grid=predictions, dynamic=dict(predictions, seconds=.05))))
        metrics = dict(precision=.5, recall=.5)
        reference = dict(metrics, tp=2, fp=2, fn=2, mean_ms=100, median_ms=100,
                         p95_ms=100, fps=10, calls=1, speedup=1, delta_pp=0)
        dynamic = dict(reference, mean_ms=50, median_ms=50, p95_ms=50, fps=20, speedup=2)
        curve = [[.1, 1], [.5, .5]]
        config = dict(threshold=.25, validation=metrics, pr=dict(evaluation=curve, validation=curve))
        methods = dict(grid=dict(config, label="Grid", evaluation=reference),
                       dynamic=dict(config, label="Динамика </script>", evaluation=dynamic))
        self.report = dict(device="cpu", target=.73, methods=methods, frames=frames)
        self.source = self.run / "report.json"
        self.source.write_text(json.dumps(self.report))

    def test_dashboard_shares_photos_and_refuses_misaligned_controls(self):
        path = self.run / "validation80"
        path.mkdir()
        (path / "report.json").write_text(json.dumps(self.report))
        target = report03.build(self.run, self.images, controls=("validation80",))
        self.assertEqual(target.name, "dashboard.html")
        content = target.read_text()
        data = json.loads(content.split("const d=", 1)[1].split(";\n", 1)[0])
        self.assertEqual(len(data["controls"]["validation80"]["results"]), 2)
        self.assertEqual(content.count("data:image/"), 6)
        self.report["frames"].reverse()
        (path / "report.json").write_text(json.dumps(self.report))
        target.unlink()
        with self.assertRaisesRegex(ValueError, "control frames"):
            report03.build(self.run, self.images, controls=("validation80",))

    def test_self_contained_report_and_orientation(self):
        path = report03.build(self.run, self.images)
        html = path.read_text()
        self.assertEqual(html.count("</script>"), 1)
        self.assertNotIn("/*DATA*/", html)
        self.assertNotIn("<script src=", html)
        data = json.loads(html.split("const d=", 1)[1].split(";\n", 1)[0])
        self.assertEqual(data["gt"], 4)
        self.assertEqual(data["methods"]["dynamic"]["reasons"]["threshold"], 1)
        self.assertEqual(data["methods"]["grid"]["reasons"]["outside"], 1)
        for frame in data["frames"]:
            self.assertTrue(frame["photo"].startswith("data:image/"))
            self.assertEqual(frame["results"]["dynamic"]["ms"], 50)
            self.assertEqual(frame["results"]["grid"]["windows"], [[0, 0, 256]])
            for key in ("v1", "v2"):
                encoded = frame["heat"][key].split(",", 1)[1]
                with Image.open(BytesIO(base64.b64decode(encoded))) as im:
                    self.assertEqual(im.size, (frame["w"] // 20, frame["h"] // 20))
                    rgba = im.convert("RGBA")
                    self.assertEqual(rgba.getpixel((0, 0))[3], 0)
                    self.assertGreater(rgba.getpixel((1, 1))[3], 200)
        with self.assertRaises(FileExistsError):
            report03.build(self.run, self.images)

    def test_reject_inconsistent_reports(self):
        row = self.report["frames"][0]
        for target, key, invalid in [
                (row, "file_name", "../00001.jpg"), (row, "width", 100),
                (row["results"]["grid"], "misses", {"1": "other"}),
                (row["results"]["dynamic"], "misses", {"0": "detector"}),
                (self.report["methods"]["dynamic"]["evaluation"], "tp", 42),
                (self.report["methods"]["grid"]["pr"], "validation", [[.5, 1.1]])]:
            old, target[key] = target[key], invalid
            self.source.write_text(json.dumps(self.report))
            with self.subTest(field=key), self.assertRaises(ValueError):
                report03.build(self.run, self.images)
            self.assertFalse((self.run / "index.html").exists())
            target[key] = old

    def test_invalid_heat(self):
        for heat in [np.ones((8, 3)), np.full((3, 8), np.nan), np.full((3, 8), 2)]:
            with self.assertRaises(ValueError):
                report03._heat(heat, portrait=False)
