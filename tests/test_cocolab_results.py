"""COCO-80 prediction transfer. No external files, accelerator or ML dependencies."""

import hashlib
import io
import json
import struct
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from tools import cocolab_results as transfer


def frame(image_id, rows):
    return (json.dumps({"id": image_id, "rows": rows}) + "\n").encode()


class COCOLabTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Both endpoints are float32. Storing the width itself as float32
        # would silently lose the fractional pixel at the left edge.
        left = 2.0**-20
        cls.row = {
            "image_id": 1,
            "category_id": 90,
            "bbox": [left, 0.0, 640.0 - left, 120.5],
            "score": 0.625,
        }
        cls.tail = b"".join(frame(i, []) for i in range(2, 5001))
        cls.raw = frame(1, [cls.row] * 100) + cls.tail

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.src = root / "predictions.jsonl"
        self.packed = root / "predictions.bin"
        self.out = root / "restored.jsonl"
        self.src.write_bytes(self.raw)

    def test_exact_restore_and_fixed_little_endian_layout(self):
        info = transfer.pack_predictions(self.src, self.packed)
        data = self.packed.read_bytes()
        self.assertEqual(len(data), 38 + 5000 * 5 + 100 * 21)
        self.assertEqual(data[:6], b"VVC80\x01")
        self.assertEqual(data[6:38], hashlib.sha256(self.raw).digest())
        self.assertEqual(
            struct.unpack_from("<IBB5f", data, 38),
            (1, 100, 90, 2.0**-20, 0.0, 640.0, 120.5, 0.625),
        )
        self.assertLessEqual(transfer._MAX_BYTES, 15 * 1024**2)
        self.assertEqual(
            info,
            {
                "frames": 5000,
                "detections": 100,
                "predictions_bytes": len(self.raw),
                "predictions_sha256": hashlib.sha256(self.raw).hexdigest(),
                "packed_bytes": len(data),
                "packed_sha256": hashlib.sha256(data).hexdigest(),
            },
        )
        self.assertEqual(transfer.restore_predictions(self.packed, self.out), info)
        self.assertEqual(self.out.read_bytes(), self.raw)

    def test_invalid_or_lossy_lines_do_not_create_output(self):
        row = self.row
        for bad in (
            {**row, "category_id": 12},
            {**row, "category_id": True},
            {**row, "image_id": 2},
            {**row, "score": 0.1},  # Python double, not a float32 score
            {**row, "score": float("nan")},
            {**row, "score": 1.25},
            {**row, "score": 0.0},
            {**row, "bbox": [0.0, 0.0, 0.0, 5.0]},
            {**row, "bbox": [0.0, 0.0, 0.1, 5.0]},
            {**row, "bbox": [-1.0, 0.0, 2.0, 5.0]},
            {**row, "bbox": [0.0, 1.0, 20.0, 640.0]},
            {**row, "extra": 0},
            {},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.src.write_bytes(frame(1, [bad]) + self.tail)
                transfer.pack_predictions(self.src, self.packed)
            self.assertFalse(self.packed.exists())

    def test_order_count_and_incomplete_inputs(self):
        for bad in (
            frame(1, [self.row, {**self.row, "score": 1.0}]) + self.tail,
            frame(1, [self.row] * 101) + self.tail,
            frame(2, []) + self.tail,
            frame(2**32, []) + self.tail,
            self.tail,
            self.raw[:-1],
            self.raw + frame(5001, []),
        ):
            with self.subTest(start=bad[:40]), self.assertRaises(ValueError):
                self.src.write_bytes(bad)
                transfer.pack_predictions(self.src, self.packed)
            self.assertFalse(self.packed.exists())

    def test_damage_and_trailing_data_do_not_create_output(self):
        transfer.pack_predictions(self.src, self.packed)
        data = self.packed.read_bytes()
        for bad in (
            data[:10],
            data[:-1],
            data + b"x",
            b"?" + data[1:],
            data[:6] + bytes(32) + data[38:],
            data[:42] + bytes([101]) + data[43:],
            data[:43] + bytes([12]) + data[44:],
            # A different valid class must still fail the embedded digest.
            data[:43] + bytes([1]) + data[44:],
            data[:44] + struct.pack("<f", float("nan")) + data[48:],
        ):
            with self.subTest(start=bad[:50]), self.assertRaises(ValueError):
                self.packed.write_bytes(bad)
                transfer.restore_predictions(self.packed, self.out)
            self.assertFalse(self.out.exists())

    def test_never_overwrite_an_existing_file_or_input(self):
        transfer.pack_predictions(self.src, self.packed)
        packed = self.packed.read_bytes()
        for func, src, dst in (
            (transfer.pack_predictions, self.src, self.packed),
            (transfer.pack_predictions, self.src, self.src),
            (transfer.restore_predictions, self.packed, self.src),
            (transfer.restore_predictions, self.packed, self.packed),
        ):
            with self.assertRaises(FileExistsError):
                func(src, dst)
        self.assertEqual(self.src.read_bytes(), self.raw)
        self.assertEqual(self.packed.read_bytes(), packed)

    def test_identifiers_and_actual_image_dimensions_are_bound_to_labels(self):
        labels = SimpleNamespace(
            imgs={i: {"width": 640, "height": 123} for i in range(1, 5001)},
            cats={
                i: {"name": "person" if i == 1 else str(i)}
                for i in transfer._CATEGORIES
            },
        )
        self.assertEqual(
            transfer._checked_rows(io.BytesIO(self.raw), labels), [self.row] * 100
        )
        labels.imgs[1]["height"] = 120
        with self.assertRaisesRegex(ValueError, "outside"):
            transfer._checked_rows(io.BytesIO(self.raw), labels)
        labels.imgs[1]["height"] = 123
        labels.imgs[5001] = labels.imgs.pop(5000)
        with self.assertRaisesRegex(ValueError, "image IDs"):
            transfer._checked_rows(io.BytesIO(self.raw), labels)
        labels.cats[12] = labels.cats.pop(90)
        with self.assertRaisesRegex(ValueError, "category IDs"):
            transfer._checked_rows(io.BytesIO(self.raw), labels)
