"""Pilot 29 launcher and export checks with synthetic files and no CUDA imports."""
import argparse
import contextlib
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from tools import launch29 as runner, pack29


class Pilot29Tests(unittest.TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.addCleanup(os.umask, os.umask(0o077))
        self.kit, self.root = self.base/"kit", self.base/"work"
        self.kit.mkdir()
        self.head = self.base/runner.HEAD
        self.head.write_bytes(b"test vote")
        for module in (pack29, runner):
            self.enterContext(patch.object(module, "HEAD_SHA", runner.sha(self.head)))
        (self.kit/runner.RF).write_bytes(b"test weights")
        self.enterContext(patch.object(runner, "WEIGHTS", runner.sha(self.kit/runner.RF)))
        self.enterContext(patch.object(runner, "DOMAINS", dict.fromkeys(runner.DOMAINS, 1)))
        files = {}
        for domain in runner.DOMAINS:
            for basename in ("_annotations.coco.json", "1.png"):
                key = f"data/{domain}/valid/{basename}"
                path = self.kit/key
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(key.encode())
                files[key] = runner.sha(path)
        runner.save(self.kit/"kit.json", dict(files=files))
        self.enterContext(patch.object(runner, "MANIFEST09", runner.sha(self.kit/"kit.json")))
        self.app = self.base/"VV-Pilot29.zip"
        self.digest = pack29.build(self.head, self.app)
        self.enterContext(patch.object(sys, "argv", [str(self.app)]))
        self.args = argparse.Namespace(work=self.root, kit09=self.kit, action="run", cpu_check=False, gpu="auto")
        self.gpu = dict(index=2, uuid="GPU-a", name="NVIDIA GeForce RTX 3090", driver="600.32")
        self.calls = []

    def simulate(self, app, kit, root, tmp, gpu, fd, measure=False):
        self.calls.append(measure)
        self.assertEqual(runner.check_kit(app), self.digest)
        self.assertEqual(runner.sha(root/runner.HEAD), runner.HEAD_SHA)
        if measure:
            self.assertEqual(runner.sha(tmp/runner.RF), runner.WEIGHTS)
            self.assertFalse((tmp/runner.RF).samefile(kit/runner.RF))
            out = tmp/"output"
            out.mkdir()
            (out/"private.png").write_bytes(b"not an output")
            runner.save(out/"config.json", dict(device="cuda", version="1.13.2", rf=runner.WEIGHTS,
                                               checkpoint=runner.HEAD_SHA, torch="2.12"))
            for key, n in runner.DOMAINS.items():
                rows = out/f"{key}.jsonl"
                rows.write_bytes(b"{}\n"*n*9)
                runner.save(out/f"{key}.json", dict(file_sha256=runner.sha(rows), cuda_gate=False))
        return {"torch": "2.12"}

    def test_reproducible_package(self):
        self.assertEqual(pack29.build(self.head, self.base/"second.zip"), self.digest)
        with ZipFile(self.app) as z:
            self.assertIn("benchmarks/budget27.py", z.namelist())
            self.assertIn("benchmarks/vote_adapter.py", z.namelist())
            self.assertTrue(all(k.endswith(".py") or k in (runner.HEAD, "LICENSE", "kit.json") for k in z.namelist()))
        status = subprocess.check_output([sys.executable, "-I", str(self.app), "status", "--work", str(self.root)])
        self.assertIn(b"No status", status)
        self.assertFalse(self.root.exists())
        with self.assertRaises(FileExistsError):
            pack29.build(self.head, self.app)
        with ZipFile(self.app, "a") as z:
            z.writestr("extra.bin", b"error")
        with self.assertRaises(ValueError):
            runner.check_kit(self.app)
        self.head.write_bytes(b"other")
        with self.assertRaises(ValueError):
            pack29.build(self.head, self.base/"bad.zip")

    def test_cpu_preflight_and_immutable_inputs(self):
        self.args.action, self.args.cpu_check = "check", True
        with patch.object(runner, "invoke", self.simulate), patch.object(runner, "select") as selector:
            runner.execute(self.args)
            selector.assert_not_called()
        self.assertEqual(self.calls, [False])
        self.assertFalse((self.root/runner.RESULT).exists())
        (self.kit/"data/uav/valid/1.png").write_bytes(b"corrupted")
        with self.assertRaisesRegex(ValueError, "uav"):
            runner.check_inputs(self.kit)
        (self.kit/runner.RF).write_bytes(b"corrupted")
        with self.assertRaisesRegex(ValueError, "weights"):
            runner.check_inputs(self.kit)

    def test_select_one_physical_card(self):
        cards = {"1": ("GPU-b", "600.32"), "2": ("GPU-a", "600.32")}
        rows = ["1, GPU-b, NVIDIA GeForce RTX 3090 Ti", "2, GPU-a, NVIDIA GeForce RTX 3090"]
        with (patch.object(runner, "available", return_value=cards), patch.object(runner, "_smi", return_value=rows),
              patch.object(runner, "still_idle", return_value=True) as idle):
            self.assertEqual(runner.select("auto"), self.gpu)
            idle.return_value = False
            with self.assertRaises(RuntimeError):
                runner.select("auto")
            with self.assertRaises(ValueError):
                runner.select("0,1")

    def test_busy_before_run_and_lock(self):
        with (patch.object(runner, "invoke", self.simulate), patch.object(runner, "select", return_value=self.gpu),
              patch.object(runner, "still_idle", return_value=False)):
            with self.assertRaisesRegex(RuntimeError, "no longer idle"):
                runner.execute(self.args)
            self.assertEqual(self.calls, [False])
            self.assertEqual(runner.read(self.root/"status.json")["status"], "FAILED")
            self.assertFalse((self.root/runner.RESULT).exists())
            with (self.root/"run.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                with self.assertRaisesRegex(RuntimeError, "already running"):
                    runner.execute(self.args)

    def test_seven_records_and_verified_split(self):
        with (patch.object(runner, "invoke", self.simulate), patch.object(runner, "select", return_value=self.gpu),
              patch.object(runner, "still_idle", return_value=True), patch.object(runner, "PART_SIZE", 200)):
            runner.execute(self.args)
            runner.execute(self.args)
            self.assertEqual(self.calls, [False, True])
            status = runner.read(self.root/"status.json")
            self.assertEqual(status["status"], "PASS")
            path = self.root/runner.RESULT
            with ZipFile(path) as z:
                self.assertEqual(len(z.namelist()), 8)
                self.assertNotIn("private.png", z.namelist())
                info = json.loads(z.read("receipt.json"))
                self.assertEqual(info["kit_sha256"], self.digest)
                self.assertEqual(info["gpu"], self.gpu)
                self.assertEqual(len(info["files"]), 7)
                for k, h in info["files"].items():
                    self.assertEqual(hashlib.sha256(z.read(k)).hexdigest(), h)
            pieces = Path(status["parts"])
            target = self.base/"copy.zip"
            runner.join(pieces, target)
            self.assertEqual(runner.sha(target), status["result_sha256"])
            with self.assertRaises(FileExistsError):
                runner.join(pieces, target)
            next(pieces.glob("*.part")).write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "Invalid part"):
                runner.join(pieces, self.base/"invalid.zip")
            runner.check_inputs(self.kit)
