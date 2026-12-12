"""Синтетические проверки. Никаких сетевых запросов, моделей или GPU."""
import csv
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image

from vv import compare, download, scenes
from vv.prepare import choose, clip, prepare, windows
import random


def fake_archive(data):
    path = data / "songdo-v2" / "train.zip"
    path.parent.mkdir(parents=True)
    rows, labels = [], []
    with ZipFile(path, "w") as z:
        for i in (1, 3, 5, 6, 8, 10):
            name = f"{i:05}.jpg"
            rows.append(dict(file_name=name, width=960, height=540, id=i))
            for cat, box in [(1, [405, 20, 33, 23]), (1, [21, 100, 19, 16]), (2, [80, 55, 7, 7])]:
                labels.append(dict(id=1+len(labels), image_id=i, category_id=cat, bbox=box))
            buf = io.BytesIO()
            Image.new("RGB", (960, 540), "#303030").save(buf, "JPEG")
            z.writestr("train/images/" + name, buf.getvalue())
        z.writestr("train/coco_annotations.json", json.dumps(dict(
            images=rows, annotations=labels, categories=[dict(id=1, name="car"),dict(id=2, name="bus")])))
    return hashlib.md5(path.read_bytes()).hexdigest()


class PipelineTests(unittest.TestCase):
    def test_windows(self):
        for w, h in [(3840, 2160), (2160, 3840)]:
            grid = windows(w, h)
            self.assertEqual(len(grid), 45)
            self.assertEqual(grid[-1], (w-512, h-512))
            self.assertEqual(len(set(grid)), 45)
        self.assertEqual(windows(200, 200), [(0, 0)])
        self.assertEqual(clip([405, 20, 33, 23], (416, 0), 512), [0,20,22,23])
        self.assertIsNone(clip([396,20,20,23], (416,0), 512))

    def test_budget(self):
        grid = windows(3840,2160)
        cars = [[75,102,40,25],[1920,1080,26,38]]
        pick = choose(grid, cars, 512, 12, random.Random(42))
        self.assertEqual(len(set(pick)), 12)
        for car in cars:
            self.assertTrue(any(clip(car, p, 512) for p in pick))
        self.assertTrue(any(not any(clip(b, p, 512) for b in cars) for p in pick))

    def test_data_flow(self):
        with TemporaryDirectory() as tmp:
            data = Path(tmp)
            digest = fake_archive(data)
            with patch.dict(download.MD5, train=digest):
                root = download.download(data=data, limit=3)
                self.assertEqual(len(list((root / "images").glob("*.jpg"))), 3)
                with self.assertRaises(ValueError):
                    prepare(data)
                download.download(data=data)
            with patch.object(scenes, "DATA", data), patch("sys.argv", ["vv.scenes"]):
                scenes.main()
            csv_path = data/"scenes"/"pilot"/"groups.csv"
            with csv_path.open() as f:
                rows = list(csv.reader(f))
            self.assertEqual(len(rows), 7)
            with self.assertRaises(ValueError):
                prepare(data, groups=csv_path)
            with csv_path.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(rows[0])
                for i, row in enumerate(rows[1:]):
                    writer.writerow([row[0], str(i//2)])
            result = prepare(data, budget=2, groups=csv_path)
            report = json.loads((result/"manifest.json").read_text())
            self.assertTrue(report["grouped"])
            for scene in ("0", "1", "2"):
                self.assertEqual(len({f["split"] for f in report["sources"] if f["scene"] == scene}), 1)
            for s, n in [("train", 8), ("valid", 12)]:
                coco = json.loads((result/s/"_annotations.coco.json").read_text())
                self.assertEqual(len(coco["images"]), n)
                self.assertEqual({a["category_id"] for a in coco["annotations"]}, {0})
                for a in coco["annotations"]:
                    x, y, w, h = a["bbox"]
                    self.assertTrue(0 <= x < x+w <= 512 and 0 <= y < y+h <= 512)
            with self.assertRaises(FileExistsError):
                prepare(data)

    def test_bad_checksum(self):
        with TemporaryDirectory() as tmp:
            data = Path(tmp)
            fake_archive(data)
            with self.assertRaises(ValueError):
                download.download(data=data)

    def test_compare(self):
        class Detector:
            def __init__(self):
                self.count = 0

            def predict(self, im, threshold):
                offset = 416 * self.count
                self.count += 1
                self.xyxy = np.array([[430-offset, 20, 460-offset, 50], [10,10,20,20]])
                self.class_id = np.array([3,5])
                self.confidence = np.array([0.88,0.7])
                self.data = {}
                return self

        image = Image.new("RGB", (928, 512))
        preds, calls = compare.predict(Detector(), image, 3, 0.25, 512, 416)
        self.assertEqual(calls, 2)
        self.assertEqual(preds.shape, (1,5))
        self.assertEqual(compare.matches(preds, [[430,20,30,30]]), 1)
        self.assertEqual(compare.matches(np.vstack([preds, preds]), [[430,20,30,30]]), 1)
        self.assertEqual(compare.matches(preds, []), 0)


if __name__ == "__main__":
    unittest.main()
