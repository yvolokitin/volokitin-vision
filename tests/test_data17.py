"""VisDrone ground truth stays lossless between training and scoring."""
from pathlib import Path
import tempfile
import unittest

from benchmarks.data17 import read_split


class VisDroneDataTests(unittest.TestCase):
    def setUp(self):
        private = tempfile.TemporaryDirectory()
        self.addCleanup(private.cleanup)
        self.root = Path(private.name)
        self.folder = self.root / "VisDrone2019-DET-train"
        self.images = self.folder / "images"
        self.labels = self.folder / "annotations"
        self.images.mkdir(parents=True)
        self.labels.mkdir()

    def pair(self, name, text):
        (self.images / f"{name}.jpg").touch()
        (self.labels / f"{name}.txt").write_bytes(text.encode())

    def test_raw_rows_and_training_geometry(self):
        self.pair("0001", "\ufeff0,3,7,9,1,1,0,1\r\n1,0,2,5,1,2,1,2,\r\n"
                          "5,8,2,4,0,0,0,0\n7,1,8,9,0,3,0,0\n4,2,4,4,1,11,0,0\n")
        frame, = read_split(self.root, "train")
        self.assertEqual(frame.rows, ((0, 3, 7, 9, 1, 1, 0, 1), (1, 0, 2, 5, 1, 2, 1, 2),
                                     (5, 8, 2, 4, 0, 0, 0, 0), (7, 1, 8, 9, 0, 3, 0, 0),
                                     (4, 2, 4, 4, 1, 11, 0, 0)))
        self.assertEqual(frame.boxes, ((1, (0, 3, 7, 12)), (2, (1, 0, 3, 5))))
        self.assertEqual(frame.ignored, ((5, 8, 7, 12), (7, 1, 15, 10), (4, 2, 8, 6)))
        self.assertEqual(frame.degenerate, ())

    def test_zero_area_rows_retained_for_audit_only(self):
        self.pair("zero", "1,2,4,0,1,4,0,0\n0,0,0,3,0,0,0,0")
        frame, = read_split(self.root, "train")
        self.assertEqual(frame.degenerate, frame.rows)
        self.assertEqual(len(frame.rows), 2)
        self.assertEqual(frame.boxes, ())
        self.assertEqual(frame.ignored, ())

    def test_deterministic_order_and_background(self):
        self.pair("z", "\n")
        self.pair("a", "".join(f"1,2,3,4,1,{i},0,0\n" for i in range(1, 11)))
        (self.images / "._z.jpg").touch()
        first, last = read_split(str(self.root), "train")
        self.assertEqual(first.name, "a")
        self.assertEqual(first.path, self.images / "a.jpg")
        self.assertEqual([k for k, _ in first.boxes], list(range(1, 11)))
        self.assertEqual(last.name, "z")
        self.assertEqual(last.rows, ())
        self.folder.rename(self.root / "VisDrone2019-DET-val")
        self.assertEqual(read_split(self.root, "val")[0].rows, first.rows)

    def test_unpaired_entries_and_unsupported_split(self):
        for split in ("test-dev", "val/../../train", ""):
            with self.assertRaises(ValueError):
                read_split(self.root, split)
        with self.assertRaisesRegex(ValueError, "Empty"):
            read_split(self.root, "train")
        (self.images / "alone.jpg").touch()
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            read_split(self.root, "train")
        self.pair("alone", "")
        (self.labels / "extra.txt").touch()
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            read_split(self.root, "train")

    def test_bad_rows_identify_file_and_line(self):
        for text in ("0,1,2", "0,1,2,3,1,2,0,1,,", "0,1,-2,3,1,2,0,1", "0,1,2,3,1.0,2,0,1",
                     "0,1,2,3,2,2,0,1", "0,1,2,3,1,12,0,1", "0,1,2,3,1,2,2,1", "0,1,2,3,1,2,0,3"):
            with self.subTest(text=text):
                self.pair("bad", "\n" + text)
                with self.assertRaisesRegex(ValueError, "bad.txt:2:"):
                    read_split(self.root, "train")
