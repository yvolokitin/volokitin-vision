"""Pilot 31 tests with small CPU fixtures, without optional detector dependencies."""
from concurrent.futures import Future
import hashlib
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from benchmarks import evidence31 as ev
from tools import launch31, pack31, verify31, bundle31 as bundle
from tools.night09 import sha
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

    def test_reproducible_build(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = [Path(tmp)/name for name in ("a.zip", "b.zip")]
            self.assertEqual(pack31.build(a), pack31.build(b))
            self.assertEqual(bundle.check_app(a), (sha(a), bundle.plan()))
            with self.assertRaises(FileExistsError):
                pack31.build(a)
            with ZipFile(b, "a") as z:
                z.writestr("extra", b"unexpected")
            with self.assertRaises(ValueError):
                bundle.check_app(b)

    def test_roundtrip_package_cache_and_rejection(self):
        jobs = bundle.plan()
        model = b"example"
        h = hashlib.sha256(model).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, spec in jobs.items():
                path = root/"jobs"/name
                path.mkdir(parents=True)
                if name.startswith("lab-"):
                    for leaf in ("model.pt", "model.f32"):
                        (path/leaf).write_bytes(model)
                (path/"excluded.log").write_text("private")
                row = dict(name=name, spec=spec, kit_sha256="test",
                           report=dict(checkpoint_sha256=h, f32_sha256=h))
                bundle.store(path, row, b"example")
            bundle.package(root, "test", jobs, dict(status="PASS", failed={}))
            file = root/bundle.RESULT
            info, rows = bundle.unpack_result(file, "test", jobs)
            self.assertEqual(len(info["models"]), 12)
            self.assertEqual(set(rows), set(jobs))
            with self.assertRaises(ValueError):
                bundle.unpack_result(file, "other", jobs)
            with ZipFile(file, "a") as z:
                z.writestr("extra.log", b"bad")
            with self.assertRaises(ValueError):
                bundle.unpack_result(file, "test", jobs)
            (path/"boxes.bin").write_bytes(b"bad")
            with self.assertRaises(ValueError):
                bundle.completed(path, name, spec, "test")

    def test_queue_recovers(self):
        jobs = bundle.plan()
        calls, done = [], []
        train = Future()
        train.set_result(None)

        def work(index, card, key):
            calls.append(key)
            if key == "lab-native-4-42" and calls.count(key) == 1:
                raise RuntimeError("interruption")

        with patch.object(launch31, "still_idle", return_value=True), patch.object(launch31.time, "sleep"):
            cards = {i: {"uuid": str(i)} for i in range(4)}
            failures = launch31.schedule(None, jobs, done, cards, train, work, lambda *_: None)
        self.assertFalse(failures)
        self.assertEqual(set(done), set(jobs))
        self.assertEqual(len(calls), 22)

    def test_missing_train_still_runs_rf(self):
        jobs, done, train = bundle.plan(), [], Future()
        train.set_exception(ValueError("unavailable"))
        with patch.object(launch31, "still_idle", return_value=True), patch.object(launch31.time, "sleep"):
            failed = launch31.schedule(None, jobs, done, {0: {"uuid": "0"}}, train,
                                       lambda *_: None, lambda *_: None)
        self.assertEqual(len(failed), 12)
        self.assertEqual(len(done), 9)
        self.assertTrue(all(k.startswith("rf-") for k in done))

    def test_offline_never_downloads(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(launch31.subprocess, "run") as call:
            with self.assertRaises(FileNotFoundError):
                launch31.training_zip(Path(tmp), Path(tmp), True)
            call.assert_not_called()

    def test_metrics_comparison(self):
        self.assertTrue(verify31.same(dict(ap=[.25]), dict(ap=[.25+1e-14])))
        self.assertFalse(verify31.same(dict(ap=[.25]), dict(ap=[.25001])))
        self.assertFalse(verify31.same([True], [1]))
