"""Small offline fixtures for the 214-job adaptive VV Field continuation."""

import tempfile
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
from time import sleep
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

from tools import fieldlab_bundle as b
from tools import launch31
from tools import launch_fieldlab as station
from tools import verify_fieldlab as verifier
from tools.night09 import read, sha

WHEN = "2026-12-14T00:00:00+00:00"
ENV = {
    "torch": "2.14.1+cu126",
    "torchvision": "0.29.1+cu126",
    "pillow": "13",
    "numpy": "2.5",
    "python": "3.12",
    "cuda": "12.6",
}
CARDS = {
    str(i): {
        "uuid": f"GPU-00000000-0000-0000-0000-00000000000{i}",
        "driver": "test",
        "versions": ENV,
        "probe": {"parameters": b.PARAMS["plain"], "loss": 1.0, "resumed": True},
    }
    for i in range(4)
}


def record(name, job, identity="fixture", uid=CARDS["0"]["uuid"], work=None):
    """Deliberately fake scores for testing decisions. These files never leave the test directory."""
    stage = job["stage"]
    value = (
        int(job["id"][1:]) / 2.0
        if stage < 4
        else 80.0
        if name == "pool-average"
        else 10.0
    )
    summary = dict.fromkeys(
        ("ap", "ap50", "ap75", "ar1", "ar10", "ar100", "ar500"), value
    )
    metrics = dict(
        summary,
        macro_ap=value,
        per_class={str(k): dict(summary, images=1, gt=2) for k in range(1, 11)},
    )
    blobs = {"vis.bin": bytes(b.PANELS[stage] * 2)}
    r = {
        "vis_frames": b.PANELS[stage],
        "metrics": metrics,
        "vis_sha256": b.digest(blobs["vis.bin"]),
    }
    if stage < 4:
        r.update(
            train_frames=5687,
            resume_step=0,
            last_fit_seconds=1.0,
            peak_bytes=1000,
            parameters=b.PARAMS["plain"],
            training_parameters=b.PARAMS[job["config"]["branch"]],
            history=[
                {"step": i, "loss": 1.0, "lr": 0.0001}
                for i in range(1024, job["steps"] + 1, 1024)
            ],
        )
    if stage < 5:
        blobs["model.pt"] = b"checkpoint"
        r["checkpoint_sha256"] = b.digest(blobs["model.pt"])
    if stage in (3, 4):
        blobs["weights.bin"] = name.encode()
        r["payload_sha256"] = b.digest(blobs["weights.bin"])
    if stage == 5:
        blobs["native.bin"] = b"native"
        r.update(
            payload_sha256=job["payload_sha256"],
            unshared=metrics,
            unshared_frames=520,
            native={domain: {} for domain in ("native8", "uav", "sea")},
            native_sha256=b.digest(blobs["native.bin"]),
        )
        r["native_timing"] = {
            k: {
                "warmup": 1,
                "ms": [2.5] * n,
                "image_ids": list(range(n)),
                "p50_ms": 2.5,
                "p95_ms": 2.5,
                "peak_allocated_bytes": 100,
                "peak_reserved_bytes": 200,
            }
            for k, n in {"native8": 4, "uav": 32, "sea": 45}.items()
        }
    row = {
        "job": job,
        "name": name,
        "report": r,
        "versions": ENV,
        "uuid": uid,
        "started": WHEN,
        "finished": WHEN,
        "kit_sha256": identity,
    }
    if work:
        work.mkdir(parents=True, exist_ok=True)
        for key, blob in blobs.items():
            (work / key).write_bytes(blob)
        b.store(work, row)
    return row


class FieldLab(unittest.TestCase):
    def test_probe_rejects_bad_records_without_hiding_internal_errors(self):
        args = SimpleNamespace(cpu_check=True, work=Path("unused"))
        with (
            patch.object(station, "invoke") as invoke,
            patch.object(station, "read", return_value={}),
            redirect_stdout(StringIO()) as log,
        ):
            self.assertEqual(station.probes(None, args, "test", -1), {})
            self.assertIn("Probe failed", log.getvalue())
            invoke.side_effect = OSError("worker could not start")
            self.assertEqual(station.probes(None, args, "test", -1), {})
            invoke.side_effect = RuntimeError("internal error")
            with self.assertRaisesRegex(RuntimeError, "internal error"):
                station.probes(None, args, "test", -1)

    def test_schedule_and_locked_selection(self):
        rows = {}
        self.assertEqual(len(set(map(b.encode, b.plan()["models"].values()))), 144)
        for stage, count in enumerate((144, 36, 24, 4, 2, 4)):
            jobs = b.stage_jobs(stage, rows)
            self.assertEqual(len(jobs), count)
            if stage == 3:
                self.assertEqual({j["id"] for j in jobs.values()}, {"f143"})
                self.assertEqual({j["seed"] for j in jobs.values()}, {42, 17, 91, 73})
            if stage == 5:
                self.assertEqual(b.decision(rows)["winner"], "pool-average")
                self.assertEqual(
                    {j["member"] for j in jobs.values()},
                    {"pool-source", "pool-average"},
                )
                self.assertEqual(
                    {j["mode"] for j in jobs.values()}, {"quality", "fast"}
                )
            rows.update({k: record(k, j) for k, j in jobs.items()})
            if stage < 3:
                with self.assertRaises(ValueError):
                    b.ranking(stage, dict(list(rows.items())[:-1]))
        self.assertFalse(b.verify_schedule(rows, "fixture"))
        self.assertEqual(sum(r["job"].get("steps", 0) for r in rows.values()), 3047424)
        locked = b.decision(rows)
        rows["confirm-source-quality"]["report"]["metrics"]["ap"] = 100.0
        self.assertEqual(locked, b.decision(rows))
        del rows["screen-f012-42"]
        with self.assertRaises(ValueError):
            b.verify_schedule(rows, "fixture")

    def test_repeat_uses_seed_mean(self):
        rows = {}
        for stage in range(3):
            rows.update({k: record(k, j) for k, j in b.stage_jobs(stage, rows).items()})
        for row in rows.values():
            if row["job"]["stage"] == 2:
                m = row["report"]["metrics"]
                score = (
                    99 if row["job"]["id"] == "f143" and row["job"]["seed"] == 42 else 0
                )
                if row["job"]["id"] != "f143":
                    score = 45
                m["ap"] = m["ap75"] = m["macro_ap"] = score
        self.assertEqual(b.ranking(2, rows)[0][0], "f136")

    def test_byte_shuffle_preserves_every_detection(self):
        raw = (
            bytes(2)
            + bytes([2, 0])
            + bytes(range(26))
            + bytes([244, 1])
            + bytes(500 * 13)
        )
        cooked = b.columns(raw, 3)
        self.assertEqual(len(cooked), len(raw))
        self.assertEqual(b.restore_columns(cooked, 3), raw)
        for bad in (raw[:-1], raw + b"x", b"\xff\xff" + raw[2:]):
            with self.assertRaises(ValueError):
                b.columns(bad, 3)
        for bad in (cooked[:-1], cooked + b"x", b"\xff\xff" + cooked[2:]):
            with self.assertRaises(ValueError):
                b.restore_columns(bad, 3)

    def test_preflight_history_and_leakage(self):
        receipt = {"runs": [{"started": WHEN, "cards": CARDS}], "finished": WHEN}
        key, job = next(iter(b.stage_jobs(0, {}).items()))
        row = record(key, job)
        self.assertEqual(verifier.check_workers(receipt, {key: row}), ENV)
        with self.assertRaises(ValueError):
            verifier.check_workers(receipt, {key: dict(row, versions={})})
        bad = deepcopy(receipt)
        bad["runs"][0]["cards"]["1"] = CARDS["0"]
        with self.assertRaises(ValueError):
            verifier.check_workers(bad, {})
        for changes in (
            {"native": {}},
            {"history": []},
            {"train_frames": 5973},
            {"peak_bytes": 0},
        ):
            altered = dict(row, report=dict(row["report"], **changes))
            with self.assertRaises(ValueError):
                b.validate(altered, key, job, "fixture")

    def test_forecast(self):
        self.assertIsNone(station.forecast([], {}, 4))
        one = station.forecast(
            [], {"screen-f000-42": {"step": 64, "steps_per_second": 10.0}}, 4
        )
        self.assertAlmostEqual(one, (144 * 6144 - 64) / 40 / 3600)

    def test_adaptive_partial_restart_and_frozen_deployment(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp)
            root = parent / "work"
            root.mkdir()
            app = parent / b.APP
            b._zip(
                app,
                {
                    "tools/pack_field32.py": b"test",
                    "LICENSE": b"test",
                    "volokitin_vision/example.py": b"example",
                    "recipes.json": b"recipe",
                },
            )
            identity = sha(app)
            args = SimpleNamespace(
                work=root,
                kit09=parent / "kit09",
                datasets=parent / "cache",
                command="run",
                cpu_check=False,
                offline=True,
            )
            attempts = []

            def execute(app, args, identity, name, uid, work, fd, job=None):
                if job is None:
                    return
                attempts.append(name)
                if name == "screen-f004-42" and attempts.count(name) == 1:
                    raise RuntimeError("interrupted worker")
                record(name, job, identity, uid, work)

            def prepare(work, cache, split, offline):
                if split == "val":
                    self.assertTrue((work / "selection.json").exists())
                    self.assertTrue((work / b.MODEL).exists())
                    raise FileNotFoundError("validation absent")

            with (
                patch.object(b, "check_app", return_value=identity),
                patch.object(station.launch32, "check_inputs"),
                patch.object(station.launch32, "archive"),
                patch.object(station, "probes", return_value=CARDS),
                patch.object(station, "now", return_value=WHEN),
                patch.object(station, "invoke", side_effect=execute),
                patch.object(launch31, "still_idle", return_value=True),
                patch.object(
                    launch31.time, "sleep", side_effect=lambda _: sleep(0.002)
                ),
                patch.object(
                    station.shutil,
                    "disk_usage",
                    return_value=SimpleNamespace(free=20 * 2**30),
                ),
                redirect_stdout(StringIO()),
            ):
                with (
                    patch.object(station.launch32, "prepare", side_effect=prepare),
                    self.assertRaises(SystemExit) as exc,
                ):
                    station.supervise(args, app, -1)
                self.assertEqual(exc.exception.code, 2)
                partial, rows, _ = b.unpack(root / b.RESULT, identity)
                self.assertEqual(
                    (len(rows), partial["status"], set(partial["failed"])),
                    (210, "PARTIAL", {"val"}),
                )
                frozen = read(root / "selection.json")
                with patch.object(station.launch32, "prepare"):
                    station.supervise(args, app, -1)
                    station.supervise(args, app, -1)
                self.assertEqual(len(attempts), b.COUNT + 1)
            packet = root / b.RESULT
            self.assertLessEqual(packet.stat().st_size, b.MAIL)
            self.assertLess(b.STORED_BOUND, b.MAIL)
            receipt, rows, evidence = b.unpack(packet, identity)
            self.assertEqual(
                (len(rows), receipt["status"], len(evidence)), (214, "PASS", 14)
            )
            self.assertEqual(verifier.check_workers(receipt, rows), ENV)
            self.assertEqual(frozen, receipt["selection"])
            parent_sha = rows[frozen["winner"]]["report"]["checkpoint_sha256"]
            b.check_deploy(app, root / b.MODEL, frozen["weight_sha256"], parent_sha)
            with ZipFile(root / b.MODEL, "a") as z:
                z.writestr("extra.py", b"changed")
            with self.assertRaises(ValueError):
                b.check_deploy(app, root / b.MODEL, frozen["weight_sha256"], parent_sha)
            with self.assertRaises(ValueError):
                b.unpack(packet, "changed")
            with ZipFile(packet, "a") as z:
                z.writestr("../bad", b"unlisted")
            with self.assertRaises(ValueError):
                b.unpack(packet, identity)
            (root / "jobs/screen-f010-42/model.pt").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                station.resume(root, identity)
