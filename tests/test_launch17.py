"""Source-only Pilot 17 packaging and mocked CUDA queue, without private data."""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
from zipfile import ZipFile, ZipInfo

from tools import launch17 as launch, pack17


class Pilot17Tests(unittest.TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.work = self.base / "work"
        self.work.mkdir()
        (self.work / "attempts").mkdir()
        self.valid = {"sample": hashlib.sha256(b"image").hexdigest()}
        self.enterContext(patch.object(launch, "COUNTS", {"train": 1, "val": 1}))
        self.enterContext(patch.object(launch, "still_idle", return_value=True))
        self.calls = []
        self.cards = {str(i): (f"GPU-{i}", {"device": "cuda"}) for i in range(4)}
        self.identity = {"kit_sha256": "b"*64}

    def write_archives(self, extra=None):
        hashes = {}
        for split in ("train", "val"):
            name = "VisDrone2019-DET-" + split
            path = self.base / (name + ".zip")
            with ZipFile(path, "w") as z:
                z.writestr(name+"/.DS_Store", b"hidden")
                z.writestr(name+"/images/sample.jpg", b"image")
                z.writestr(name+"/annotations/sample.txt", b"annotation")
                if extra is not None and split == "val":
                    z.writestr(extra, b"unexpected")
            hashes[split] = launch.sha(path)
        self.enterContext(patch.object(launch, "DATASETS", hashes))

    def test_extract_and_check_both_original_and_cache(self):
        self.write_archives()
        launch.prepare(self.base, self.work)
        launch.prepare(self.base, self.work)
        data = self.work / "data/VisDrone2019-DET-train"
        self.assertFalse((data / ".DS_Store").exists())
        (data / "images/sample.jpg").write_bytes(b"other")
        with self.assertRaisesRegex(ValueError, "Changed data"):
            launch.prepare(self.base, self.work)
        (self.base / "VisDrone2019-DET-val.zip").write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "Wrong SHA"):
            launch.prepare(self.base, self.work)

    def test_reject_unsafe_members(self):
        link = ZipInfo("VisDrone2019-DET-val/images/linked.jpg")
        link.external_attr = 0o120777 << 16
        for member in ("../escape", "/absolute", "VisDrone2019-DET-val/other.py",
                       "VisDrone2019-DET-val/images/other.jpg", link):
            self.write_archives(member)
            with self.assertRaises(ValueError):
                launch.prepare(self.base, self.work)
            self.assertFalse((self.work / "data").exists())
            self.assertFalse((self.work / "escape").exists())

    def test_source_only_reproducible_zipapp(self):
        path = self.base / "VV-Pilot17.zip"
        digest = pack17.build(path)
        self.assertEqual(digest, pack17.build(self.base / "again.zip"))
        self.assertEqual(launch.check_kit(path)["kit_sha256"], digest)
        with ZipFile(path) as z:
            self.assertIn("benchmarks/vision17.py", z.namelist())
            self.assertIn("volokitin_vision/detectors/spatial.py", z.namelist())
            for key in z.namelist():
                self.assertTrue(key.endswith(".py") or key in ("plan.json", "kit.json", "LICENSE"))
                self.assertNotIn("carmap", key)
        self.assertIn("No status", subprocess.check_output(
            [sys.executable, "-I", str(path), "status", "--work", str(self.work)], text=True))
        with self.assertRaises(FileExistsError):
            pack17.build(path)
        with ZipFile(path, "a") as z:
            z.writestr("surprise", b"bad")
        with self.assertRaises(ValueError):
            launch.check_kit(path)

    def simulate(self, argv, **kwargs):
        self.assertEqual(argv[1:4], ["-I", "-B", "-u"])
        self.assertIn(kwargs["env"]["CUDA_VISIBLE_DEVICES"], [c[0] for c in self.cards.values()])
        path = Path(argv[argv.index("--output")+1])
        mode, seed = path.parent.name.split("-")[:2]
        self.calls.append((path.name, mode, seed))
        path.mkdir()
        common = dict(mode=mode, seed=int(seed), frames=1, device="cuda")
        if "train" in argv:
            self.assertIn("20000", argv)
            self.assertIn("12", argv)
            checkpoint = path / "model.pt"
            checkpoint.write_bytes(b"private-"+mode.encode()+seed.encode())
            info = dict(**common, steps=20000, batch=12, loss_final=.5,
                        checkpoint_sha256=launch.sha(checkpoint), visits=60000, seen=1,
                        train_sha256="1"*64, batches_sha256="2"*64)
        else:
            self.assertIn("evaluate", argv)
            checkpoint = Path(argv[argv.index("--checkpoint")+1])
            pred = path / "predictions.jsonl"
            sample = dict(name="sample", width=1920, height=1080, detections=[[1, 2, 20, 40, .9, 1, -1, -1]],
                          sha256=self.valid["sample"], ms=4)
            pred.write_text(json.dumps(sample)+"\n")
            info = dict(**common, checkpoint_sha256=launch.sha(checkpoint), predictions_sha256=launch.sha(pred),
                        metrics=dict.fromkeys(launch.METRICS, .23), evaluation_sha256="a"*64)
        launch.save(path / "report.json", info)

    def execute(self, runner, cards=None):
        done = launch.completed(self.work, self.valid)
        with patch.object(launch.subprocess, "run", side_effect=runner):
            return launch.schedule(self.base / "app.zip", self.work, cards or self.cards,
                                   self.identity, self.valid, done)

    def test_four_workers_have_one_device_each(self):
        start = threading.Barrier(4, timeout=15)
        seen = set()
        def fake(argv, **kwargs):
            uid = kwargs["env"]["CUDA_VISIBLE_DEVICES"]
            if uid not in seen:
                seen.add(uid)
                start.wait()
            self.simulate(argv, **kwargs)

        self.assertEqual(self.execute(fake), 0)
        self.assertEqual(len(seen), 4)
        self.assertEqual(len(self.calls), 12)
        self.assertEqual(set(launch.completed(self.work, self.valid)), set(launch.plan()))
        state = launch.read(self.work / "status.json")
        self.assertEqual(state["status"], "PASS")
        self.assertFalse(state["failed"])
        self.assertEqual(self.execute(fake), 0)
        self.assertEqual(len(self.calls), 12)
        for file in (launch.SUMMARY, launch.RESULT):
            with ZipFile(self.work / file) as z:
                self.assertFalse(any(n.endswith(".pt") for n in z.namelist()))
                count = sum(n.endswith(launch.PRED) for n in z.namelist())
                self.assertEqual(count, 6 if file == launch.RESULT else 0)
                for line in z.read("SHA256SUMS").decode().splitlines():
                    digest, member = line.split("  ", 1)
                    self.assertEqual(hashlib.sha256(z.read(member)).hexdigest(), digest)
        (self.work / "jobs/appearance-42/fit/model.pt").write_bytes(b"wrong")
        with self.assertRaises(ValueError):
            launch.completed(self.work, self.valid)

    def test_resume_fit_after_evaluation_exit_and_honor_stop(self):
        def abort(argv, **kwargs):
            if "evaluate" in argv:
                (self.work / "STOP").touch()
                raise subprocess.CalledProcessError(1, argv)
            self.simulate(argv, **kwargs)

        self.assertEqual(self.execute(abort, {"0": self.cards["0"]}), 2)
        self.assertEqual(self.calls, [("fit", "appearance", "42")])
        self.assertEqual(launch.read(self.work / "status.json")["status"], "PARTIAL")
        (self.work / "STOP").unlink()
        self.assertEqual(self.execute(self.simulate), 0)
        self.assertEqual(len(self.calls), 12)
        self.assertEqual(self.calls.count(("fit", "appearance", "42")), 1)

    def test_foreground_entrypoint_pins_the_kit_and_rechecks_before_resume(self):
        def fake(argv, **kwargs):
            self.assertEqual(len(kwargs["pass_fds"]), 1)
            self.simulate(argv, **kwargs)

        self.write_archives()
        original = self.base / "VV-Pilot17.zip"
        work = self.base / "separate"
        with patch.object(pack17, "DATASETS", launch.DATASETS):
            pack17.build(original)
        args = [str(original), "run", "--work", str(work), "--data", str(self.base)]
        with (patch.object(sys, "argv", args), patch.object(launch, "available", return_value={"0": ("GPU-0", "drv")}),
              patch.object(launch, "probe", return_value={"device": "cuda"}),
              patch.object(launch.subprocess, "run", side_effect=fake)):
            self.assertEqual(launch.main(), 0)
            self.assertEqual(launch.sha(original), launch.sha(work / "kit.zip"))
            self.assertEqual(self.calls.count(("eval", "appearance", "42")), 1)
            self.assertEqual(launch.main(), 0)
            self.assertEqual(len(self.calls), 12)
            (work / "kit.zip").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "kit copy"):
                launch.main()

    def test_changed_rows_and_different_paired_inputs_rejected(self):
        self.assertEqual(self.execute(self.simulate), 0)
        folder = self.work / "jobs/detail-42"
        pred = folder / launch.PRED
        pred.write_bytes(pred.read_bytes()*2)
        with self.assertRaises(ValueError):
            launch.completed(self.work, self.valid)
        pred.write_bytes(pred.read_bytes().splitlines(keepends=True)[0])
        report, receipt = folder / "fit/report.json", folder / "fit/receipt.json"
        launch.save(report, dict(launch.read(report), batches_sha256="b"*64))
        launch.save(receipt, dict(launch.read(receipt), report_sha256=launch.sha(report)))
        with self.assertRaisesRegex(ValueError, "Paired"):
            launch.completed(self.work, self.valid)

    def test_lock(self):
        with launch.lock(self.work):
            with self.assertRaises(RuntimeError), launch.lock(self.work):
                pass

    def test_child_keeps_queue_lock_if_supervisor_dies(self):
        with launch.lock(self.work) as descriptor:
            worker = subprocess.Popen([sys.executable, "-I", "-c", "import sys; sys.stdin.read()"],
                                      stdin=subprocess.PIPE, pass_fds=(descriptor,))
        with worker:
            with self.assertRaises(RuntimeError), launch.lock(self.work):
                pass
        with launch.lock(self.work):
            self.assertEqual(worker.returncode, 0)

    def test_return_verifier_recounts_from_local_raw_labels(self):
        from PIL import Image
        from benchmarks import data17, vismetric17, vision17

        kit = self.base / "kit.zip"
        pack17.build(kit)
        self.identity = launch.check_kit(kit)
        split = self.base / "VisDrone2019-DET-val"
        (split / "images").mkdir(parents=True)
        (split / "annotations").mkdir()
        Image.new("RGB", (1920, 1080)).save(split / "images/sample.jpg")
        (split / "annotations/sample.txt").write_text("1,2,20,40,1,1,0,0\n")
        frames = data17.read_split(self.base, "val")
        fingerprint, self.valid = vision17.identity(frames)
        metrics = vismetric17.score({"sample": frames[0].rows},
                                    {"sample": [[1, 2, 20, 40, .9, 1, -1, -1]]})

        def fake(argv, **kwargs):
            self.simulate(argv, **kwargs)
            if "evaluate" in argv:
                report = Path(argv[argv.index("--output")+1]) / "report.json"
                launch.save(report, dict(launch.read(report), metrics=metrics, evaluation_sha256=fingerprint))

        self.assertEqual(self.execute(fake), 0)
        with patch.object(pack17, "COUNTS", launch.COUNTS):
            result = pack17.verify(kit, self.work / launch.RESULT, self.base)
            self.assertEqual(result["detail-17"]["ap"], 100)
            with self.assertRaisesRegex(ValueError, "complete"):
                pack17.verify(kit, self.work / launch.SUMMARY, self.base)
            (split / "annotations/sample.txt").write_text("1,2,20,40,1,2,0,0\n")
            with self.assertRaisesRegex(ValueError, "Changed model"):
                pack17.verify(kit, self.work / launch.RESULT, self.base)

    def test_verified_parts_and_no_overwrite(self):
        with patch.object(launch, "PART_SIZE", 800):
            self.assertEqual(self.execute(self.simulate), 0)
            folder = self.work / launch.read(self.work / "status.json")["parts"]
            self.assertGreater(len(list(folder.glob("*.part"))), 1)
            target = self.base / "combined.zip"
            launch.join(folder, target)
            self.assertEqual(target.read_bytes(), (self.work / launch.RESULT).read_bytes())
            with self.assertRaises(FileExistsError):
                launch.join(folder, target)
            next(folder.glob("*.part")).write_bytes(b"damaged")
            second = self.base / "invalid.zip"
            with self.assertRaises(ValueError):
                launch.join(folder, second)
            self.assertFalse(second.exists())
