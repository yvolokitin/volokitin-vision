"""Portable kit checks with synthetic files and no detector or GPU imports."""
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

from tools import launch29, launch30 as runner, pack30


class Pilot30Tests(unittest.TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.console = self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.addCleanup(os.umask, os.umask(0o077))
        self.kit, self.root = self.base/"kit", self.base/"work"
        self.kit.mkdir()
        self.head = self.base/runner.HEAD
        self.head.write_bytes(b"test-vote")
        for module in (pack30, runner):
            self.enterContext(patch.object(module, "HEAD_SHA", runner.sha(self.head)))
        (self.kit/runner.RF).write_bytes(b"test-weights")
        for module in (launch29, runner):
            self.enterContext(patch.object(module, "WEIGHTS", runner.sha(self.kit/runner.RF)))
            self.enterContext(patch.object(module, "DOMAINS", dict.fromkeys(runner.DOMAINS, 1)))
        files = {}
        for domain in runner.DOMAINS:
            for basename in ("_annotations.coco.json", "1.png"):
                key = f"data/{domain}/valid/{basename}"
                path = self.kit/key
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(key.encode())
                files[key] = runner.sha(path)
        runner.save(self.kit/"kit.json", dict(files=files))
        self.enterContext(patch.object(launch29, "MANIFEST09", runner.sha(self.kit/"kit.json")))
        self.app = self.base/"VV-Pilot30.zip"
        self.digest = pack30.build(self.head, self.app)
        self.enterContext(patch.object(sys, "argv", [str(self.app)]))
        self.args = argparse.Namespace(work=self.root, kit09=self.kit, action="run", cpu_check=False, gpu="auto")
        self.gpu = dict(index=2, uuid="GPU-a", name="NVIDIA GeForce RTX 3090", driver="600.32")
        self.calls = []
        self.enterContext(patch.object(runner, "invoke", side_effect=self.simulate))
        self.selector = self.enterContext(patch.object(runner, "select", return_value=self.gpu))
        self.idle = self.enterContext(patch.object(runner, "still_idle", return_value=True))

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
                rows.write_bytes(b"{}\n"*n*36)
                runner.save(out/f"{key}.json", dict(file_sha256=runner.sha(rows), cuda_gate=key == "native8",
                                                     deployment_gate=True))
                if key == "native8":
                    # The locked producer is alive and only one domain is finished.
                    runner.status(root)
                    self.assertIn("RUNNING 36/108", self.console.getvalue())
        return {"torch": "2.12"}

    def test_kit_identity_and_read_only_status(self):
        self.assertEqual(pack30.build(self.head, self.base/"second.zip"), self.digest)
        with ZipFile(self.app) as z:
            self.assertIn("benchmarks/pilot30.py", z.namelist())
            self.assertEqual(z.read("benchmarks/protocol30.md"), (pack30.ROOT/"benchmarks/protocol30.md").read_bytes())
            self.assertIn("benchmarks/routes30.py", z.namelist())
            self.assertIn("benchmarks/limits28.py", z.namelist())
            self.assertIn("tools/launch29.py", z.namelist())
            self.assertEqual(json.loads(z.read("kit.json"))["format"], "vv-pilot30/1")
        cmd = [sys.executable, "-I", str(self.app), "status", "--work", str(self.root)]
        self.assertIn(b"No status", subprocess.check_output(cmd))
        self.assertFalse(self.root.exists())
        with self.assertRaises(FileExistsError):
            pack30.build(self.head, self.app)
        with ZipFile(self.app, "a") as z:
            z.writestr("extra.py", b"error")
        with self.assertRaises(ValueError):
            runner.check_kit(self.app)
        self.head.write_bytes(b"other")
        with self.assertRaises(ValueError):
            pack30.build(self.head, self.base/"wrong.zip")

    def test_preflight_and_immutable_inputs(self):
        self.args.action, self.args.cpu_check = "check", True
        runner.execute(self.args)
        self.selector.assert_not_called()
        self.assertEqual(self.calls, [False])
        self.assertFalse((self.root/runner.RESULT).exists())
        (self.kit/"data/uav/valid/1.png").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "uav"):
            runner.execute(self.args)
        self.assertEqual(self.calls, [False])

    def test_background_parent_and_busy_before_measurement(self):
        self.args.action = "start"
        with patch.object(runner, "detach", return_value=False) as detach:
            runner.execute(self.args)
            detach.assert_called_once_with(self.root.resolve())
        self.assertEqual(self.calls, [False])
        self.args.action = "run"
        self.idle.return_value = False
        with self.assertRaisesRegex(RuntimeError, "no longer idle"):
            runner.execute(self.args)
        self.assertEqual(runner.read(self.root/"status.json")["status"], "FAILED")
        self.assertFalse((self.root/runner.RESULT).exists())
        with (self.root/"run.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            with self.assertRaisesRegex(RuntimeError, "already running"):
                runner.execute(self.args)
        runner.save(self.root/"status.json", {"status": "RUNNING", "attempt": "stale"})
        runner.status(self.root)
        self.assertIn("INTERRUPTED", self.console.getvalue())

    def test_valid_return_gates_separate_and_mail_round_trip(self):
        with patch.object(runner, "PART_SIZE", 200):
            runner.execute(self.args)
            runner.execute(self.args)
            self.assertEqual(self.calls, [False, True])
            status = runner.read(self.root/"status.json")
            self.assertEqual(status["status"], "PASS")
            self.assertFalse(status["all_cuda_gates"])
            self.assertTrue(status["all_deployment_gates"])
            self.assertTrue(status["cuda_gate"]["native8"])
            path = self.root/runner.RESULT
            with ZipFile(path) as z:
                self.assertEqual(len(z.namelist()), 8)
                self.assertNotIn("private.png", z.namelist())
                info = json.loads(z.read("receipt.json"))
                self.assertEqual(info["format"], "vv-pilot30-results/1")
                self.assertEqual(info["kit_sha256"], self.digest)
                self.assertEqual(info["gpu"], self.gpu)
                self.assertEqual(len(info["files"]), 7)
                for k, h in info["files"].items():
                    self.assertEqual(hashlib.sha256(z.read(k)).hexdigest(), h)
            pieces = Path(status["parts"])
            self.assertGreater(len(list(pieces.glob("*.part"))), 1)
            target = self.base/"copy.zip"
            runner.join(pieces, target)
            self.assertEqual(runner.sha(target), status["result_sha256"])
            with self.assertRaises(FileExistsError):
                runner.join(pieces, target)
            next(pieces.glob("*.part")).write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "Invalid part"):
                runner.join(pieces, self.base/"invalid.zip")
            self.assertFalse((self.base/"invalid.zip").exists())
            runner.check_inputs(self.kit)
            path.write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "Changed result archive"):
                runner.status(self.root)

    def test_no_return_for_incomplete_measurement(self):
        original = runner.package

        def truncate(root, tmp, *args):
            path = tmp/"output/native8.jsonl"
            path.write_bytes(b"{}\n" * 35)
            runner.save(path.with_suffix(".json"), dict(file_sha256=runner.sha(path), cuda_gate=True))
            return original(root, tmp, *args)

        with patch.object(runner, "package", side_effect=truncate), self.assertRaisesRegex(ValueError, "native8"):
            runner.execute(self.args)
        self.assertEqual(runner.read(self.root/"status.json")["status"], "FAILED")
        self.assertFalse((self.root/runner.RESULT).exists())

    def test_work_must_be_separate(self):
        self.args.work = self.kit/"child"
        with self.assertRaisesRegex(ValueError, "outside"):
            runner.execute(self.args)
        self.assertFalse(self.args.work.exists())
