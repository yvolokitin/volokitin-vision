"""Exercise the overnight scheduler without torch, a station or private assets."""
from collections import Counter
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from tools import night09 as n


class Night09Tests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))

    def test_paired_plan_and_fresh_processes(self):
        plan = n.plan()
        self.assertEqual(len(plan), 37)
        self.assertEqual(Counter(job["kind"] for job in plan.values()),
                         dict(reference=1, center=20, coco=4, rf=12))
        for name, spec in plan.items():
            commands = n.commands(self.root, spec, self.root / name, "cuda")
            if spec["kind"] in {"rf", "center"}:
                self.assertEqual(len(commands), 2)
                self.assertIn(str(self.root / name / "fit/model.pt"), commands[1])
                self.assertNotIn("--weights", commands[1])
            if spec.get("variant") == "base":
                other = plan[name.replace("base", "detail")]
                self.assertEqual(dict(spec, variant="detail"), other)

    def test_selected_devices_and_busy_cards(self):
        devices = [f"{i}, GPU-{i}, RTX 3090, 22222, 1, 580" for i in range(7)]
        devices += ["7, GPU-7, RTX 3090, 22222, 80, 580", "8, GPU-8, RTX 3090, 123, 0, 580"]
        with patch.dict(os.environ, {}, clear=True), patch.object(
                n, "_smi", side_effect=lambda q: devices if q.startswith("--query-gpu=") else ["GPU-1"]):
            self.assertEqual(list(n.available("auto")), ["0", "2", "3", "4"])
            for index in ("1", "7", "8"):
                with self.assertRaises(RuntimeError):
                    n.available(index)
            os.environ["CUDA_VISIBLE_DEVICES"] = "GPU-3,GPU-1"
            self.assertEqual(list(n.available("auto")), ["3"])
            os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"
            with patch.object(n.subprocess, "check_output", return_value='["GPU-5","GPU-3"]'):
                self.assertEqual(list(n.available("auto")), ["3", "5"])

    def test_private_extraction_and_recheck(self):
        source = self.root / "kit.zip"
        data = {"plan.json": n.encode(n.plan()), "rf-detr-small.pth": b"test"}
        hashes = {k: hashlib.sha256(v).hexdigest() for k, v in data.items()}
        manifest = dict(format="vv-pilot09/1", files=hashes, launcher_sha256=hashlib.sha256(b"").hexdigest())
        with ZipFile(source, "x") as z:
            for name, contents in data.items():
                z.writestr(name, contents)
            z.writestr("__main__.py", b"")
            z.writestr("kit.json", n.encode(manifest))
        with patch.object(n, "WEIGHTS", hashes["rf-detr-small.pth"]), patch.object(n.shutil, "disk_usage") as disk:
            disk.return_value.free = 20 * 2**30
            fingerprint = n.extract(source, self.root)
            self.assertEqual(n.extract(source, self.root), fingerprint)
            (self.root / "kit/plan.json").write_bytes(b"{}")
            with self.assertRaises(ValueError):
                n.extract(source, self.root)

    def test_exclusive_run_and_stale_status(self):
        with n.lock(self.root):
            with self.assertRaises(RuntimeError):
                with n.lock(self.root):
                    self.fail("Duplicate run accepted")
        state = dict(status="RUNNING", total=37, done={}, active={}, failed={}, skipped={}, updated="old")
        n.save(self.root / "status.json", state)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            n.show(self.root)
        self.assertIn("INTERRUPTED", out.getvalue())

    def test_resume_only_incomplete_jobs_and_fallback_card(self):
        cards = {"0": ("busy", ""), "1": ("idle", "")}
        identity = dict(device="cuda", kit_sha256="fixture")
        n.save(self.root / "environment.json", {"1": {}})
        calls = Counter()

        def run(root, name, job, gpu, uid, ident, deadline):
            self.assertEqual((gpu, uid), ("1", "idle"))
            calls[name] += 1
            if name == "gate-detail" and calls[name] == 1:
                raise RuntimeError("simulate a failed gate")
            dest = root / "jobs" / name
            dest.mkdir()
            (dest / "run.log").write_text("private")
            (dest / "fit").mkdir()
            (dest / "fit/model.pt").write_bytes(b"private")
            receipt = dict(job=job, gpu=gpu, identity=ident, sha256=n.hashes(dest), summary={}, seconds=1)
            n.save(dest / "receipt.json", receipt)
            return receipt

        with patch.object(n, "run_job", side_effect=run), patch.object(
                n, "still_idle", side_effect=lambda gpu, uid: uid == "idle"), patch.object(
                n, "checked_report", return_value={}):
            self.assertEqual(n.execute(self.root, cards, identity, .1), 2)
            state = n.read(self.root / "status.json")
            self.assertEqual((len(state["done"]), len(state["skipped"])), (27, 9))
            self.assertTrue(all(name.startswith("detail-") for name in state["skipped"]))
            self.assertEqual(n.execute(self.root, cards, identity, .1), 0)
            self.assertEqual(calls, Counter(n.plan().keys()) + Counter({"gate-detail": 1}))
            with ZipFile(self.root / n.RESULT) as z:
                self.assertEqual(json.loads(z.read("status.json"))["status"], "PASS")
                self.assertFalse(any(f.endswith((".log", ".pt")) for f in z.namelist()))
                self.assertIsNone(z.testzip())
            (self.root / "jobs/gate-base/fit/model.pt").write_bytes(b"tamper")
            with self.assertRaises(ValueError):
                n.execute(self.root, cards, identity, .1)

    def test_stop_before_dispatch(self):
        n.save(self.root / "environment.json", {})
        (self.root / "STOP").touch()
        with patch.object(n, "run_job") as worker:
            self.assertEqual(n.execute(self.root, {"0": ("", "")}, {"device": "cpu"}, 1), 2)
            worker.assert_not_called()
        self.assertEqual(len(n.read(self.root / "status.json")["skipped"]), len(n.plan()))

    def test_error_category_does_not_export_traceback(self):
        logfile = self.root / "run.log"
        logfile.write_text("/home/user/private data CUDA out of memory\n")
        self.assertEqual(n.diagnosis(logfile), "out of memory")
        logfile.write_text("/home/user/private data")
        self.assertEqual(n.diagnosis(logfile), "see local run.log")
