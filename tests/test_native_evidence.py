"""Verify the binary evidence format and scoring independently of the model."""
from types import SimpleNamespace
import unittest

from benchmarks import evidence31 as ev
from volokitin_vision.detectors import Category, Detection


def datasets():
    frame = SimpleNamespace(width=7680, height=4320, image_id=7,
                            groups=(("group_id", "A"),), annotation_ids=(5,),
                            boxes=((1, (100., 100., 104., 109.)),))
    return {"one": SimpleNamespace(valid=(frame,), categories=(Category(1, "person", 0),))}


def det(box, score=.5):
    return Detection(1, "person", score, box, 0, (0, 0, 7680, 4320))


class Evidence31(unittest.TestCase):
    def test_roundtrip(self):
        ds = datasets()
        rows = [det((7679.9999, .2, 7680., 4320.), .2), det((100., 100., 104., 109.))]
        raw = ev.pack(ds, {"one": {7: rows}})
        decoded = ev.unpack(ds, raw)
        self.assertEqual(raw, ev.pack(ds, decoded))
        self.assertGreater(decoded["one"][7][1].xyxy[2], decoded["one"][7][1].xyxy[0])
        score = ev.summarize(ds, raw)["one"]
        self.assertEqual(score["matched"]["tiny_tp"], 1)
        self.assertEqual(score["matched"]["fp"], 0)
        self.assertEqual(score["after_cap"]["tiny_supported"], 1)
        self.assertEqual(score["ap"], 1)
        for data in (raw[:-1], raw+b"x", b"VV31", raw[:5]+bytes(6)+raw[11:]):
            with self.assertRaises(ValueError):
                ev.unpack(ds, data)

    def test_invalid_predictions(self):
        ds = datasets()
        ok = (0., 0., 10., 10.)
        for invalid in ([], [det(ok)]*501, [det(ok, float("nan"))], [det((0, 0, 7681, 100))]):
            with self.assertRaises(ValueError):
                ev.pack(ds, {"one": {7: invalid} if invalid else {}})
