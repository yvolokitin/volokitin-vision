"""Small, offline checks of the station launcher, promotion graph and transport."""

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

from tools import bundle32 as b
from tools import launch31, pack32, verify32
from tools import launch32 as launcher
from tools.night09 import read, sha

WHEN = "2026-12-14T00:00:00+00:00"
ENV = {
    "torch": "2.14.1+cu126",
    "torchvision": "0.29.1+cu126",
    "numpy": "2.5.4",
    "cuda": "12.6",
    "pillow": "13.0.0",
    "python": "3.12.16",
}
CARDS = {
    str(i): {
        "uuid": f"GPU-00000000-0000-0000-0000-00000000000{i}",
        "driver": "test",
        "versions": ENV,
        "probe": {"parameters": b.PARAMETERS[48], "loss": 2.5},
    }
    for i in range(4)
}


def record(job, identity="example", uuid=CARDS["0"]["uuid"], folder=None):
    """Test fixture. Never interpreted as trained model or real measurements."""
    stage = job["stage"]
    name = f"{b.STAGES[stage]}-{job['id']}-{job['seed']}"
    value = int(job["id"][1:]) / 2.0
    summary = dict.fromkeys(
        ("ap", "ap50", "ap75", "ar1", "ar10", "ar100", "ar500"), value
    )
    metrics = dict(
        summary,
        macro_ap=value,
        per_class={str(k): dict(summary, images=1, gt=2) for k in range(1, 11)},
    )
    width = job["config"]["width"]
    payload = {"model.pt": b"local", "vis.bin": b"fixture"}
    history = [
        {"step": i, "loss": 1.0, "lr": 0.0001}
        for i in range(512, job["steps"] + 1, 512)
    ]
    r = {
        "train_frames": 6174 if stage == 3 else 5421,
        "vis_frames": b.PANEL[stage],
        "last_fit_seconds": 1.0,
        "peak_fit_bytes": 1000,
        "checkpoint_sha256": b.digest(payload["model.pt"]),
        "vis_sha256": b.digest(payload["vis.bin"]),
        "weights_sha256": b.digest(b"unused"),
        "parameters": b.PARAMETERS[width],
        "metrics": metrics,
        "history": history,
    }
    if stage == 3:
        payload.update(
            {"model.bin": bytes(b.WEIGHTS_BYTES[width]), "native.bin": b"native"}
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
            for k, n in b.DOMAINS.items()
        }
        r.update(
            native={domain: {} for domain in ("native8", "uav", "sea")},
            native_sha256=b.digest(payload["native.bin"]),
            weights_sha256=b.digest(payload["model.bin"]),
        )
    row = {
        "job": job,
        "name": name,
        "report": r,
        "versions": ENV,
        "uuid": uuid,
        "started": WHEN,
        "finished": WHEN,
        "kit_sha256": identity,
    }
    if folder:
        for path, data in payload.items():
            (folder / path).write_bytes(data)
        b.store(folder, row)
    return row


class SearchTests(unittest.TestCase):
    def test_probe_rejects_bad_records_without_hiding_internal_errors(self):
        args = SimpleNamespace(cpu_check=True, work=Path("unused"))
        with (
            patch.object(launcher, "invoke") as invoke,
            patch.object(launcher, "read", return_value={}),
            redirect_stdout(StringIO()) as log,
        ):
            self.assertEqual(launcher.probes(None, args, "test", -1), {})
            self.assertIn("Probe failed", log.getvalue())
            invoke.side_effect = OSError("worker could not start")
            self.assertEqual(launcher.probes(None, args, "test", -1), {})
            invoke.side_effect = RuntimeError("internal error")
            with self.assertRaisesRegex(RuntimeError, "internal error"):
                launcher.probes(None, args, "test", -1)

    def test_graph(self):
        rows = {}
        self.assertEqual(len(set(map(b.encode, b.plan()["models"].values()))), 128)
        for stage, count in enumerate((128, 24, 12, 3)):
            jobs = b.stage_jobs(stage, rows)
            self.assertEqual(len(jobs), count)
            if stage:
                self.assertEqual(max(j["id"] for j in jobs.values()), "p127")
                self.assertEqual(
                    min(j["id"] for j in jobs.values()),
                    f"p{128 - b.SURVIVORS[stage]:03}",
                )
            rows.update({name: record(job) for name, job in jobs.items()})
            if stage < 3:
                with self.assertRaises(ValueError):
                    b.ranking(stage, dict(list(rows.items())[:-1]))
        self.assertEqual(sum(r["job"]["steps"] for r in rows.values()), 753664)
        self.assertTrue(b.verify_schedule(rows, "example"))
        with self.assertRaises(ValueError):
            b.ranking(3, rows)
        with self.assertRaises(ValueError):
            b.verify_schedule(
                {k: v for k, v in rows.items() if k != "screen-p127-42"}, "example"
            )
        rows["screen-p127-42"]["report"]["native"] = {}
        with self.assertRaises(ValueError):
            b.verify_schedule(rows, "example")

    def test_ranking_ties_and_multi_seed(self):
        rows = {}
        for stage in range(3):
            jobs = b.stage_jobs(stage, rows)
            rows.update({name: record(job) for name, job in jobs.items()})
        for row in rows.values():
            if row["job"]["stage"] == 2:
                m = row["report"]["metrics"]
                value = (
                    99 if row["job"]["id"] == "p127" and row["job"]["seed"] == 42 else 0
                )
                if row["job"]["id"] != "p127":
                    value = 40
                m["ap"] = m["ap75"] = m["per_class"]["1"]["ap"] = value
        self.assertEqual(
            [key for key, _ in b.ranking(2, rows)], ["p124", "p125", "p126", "p127"]
        )

    def test_reproducibility_and_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, c = Path(tmp) / "a.zip", Path(tmp) / "b.zip"
            self.assertEqual(pack32.build(a), pack32.build(c))
            self.assertEqual(b.check_app(a), sha(a))
            with self.assertRaises(FileExistsError):
                pack32.build(a)
            with ZipFile(c, "a") as z:
                z.writestr("unexpected", b"x")
            with self.assertRaises(ValueError):
                b.check_app(c)

    def test_offline_never_fetches(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(launcher.subprocess, "run") as call,
            patch.object(launcher.Path, "home", return_value=Path(tmp)),
        ):
            with self.assertRaises(FileNotFoundError):
                launcher.archive(Path(tmp), Path(tmp), "train", offline=True)
            call.assert_not_called()

    def test_approximation_needs_measured_throughput(self):
        self.assertIsNone(launcher.estimate([], {}, 4))
        first = launcher.estimate(
            [], {"screen-p000-42": {"step": 128, "steps_per_second": 20.0}}, 4
        )
        later = launcher.estimate(
            ["screen-p000-42"],
            {"screen-p001-42": {"step": 128, "steps_per_second": 20.0}},
            4,
        )
        self.assertGreater(first, later)
        self.assertGreater(first, 2.0)

    def test_environment_card_and_stage_consistency(self):
        job = next(iter(b.stage_jobs(0, {}).values()))
        rows = {"one": record(job)}
        report = {"runs": [{"started": WHEN, "cards": CARDS}], "finished": WHEN}
        self.assertEqual(verify32.check_workers(report, rows), ENV)
        rows["two"] = deepcopy(rows["one"])
        rows["two"]["uuid"] = "unused"
        with self.assertRaises(ValueError):
            verify32.check_workers(report, rows)
        duplicate = {"0": CARDS["0"], "1": CARDS["0"]}
        with self.assertRaises(ValueError):
            launcher.check_environment(duplicate, {}, [])
        with self.assertRaises(ValueError):
            verify32.check_workers(
                {"runs": [{"started": WHEN, "cards": duplicate}], "finished": WHEN}, {}
            )
        with self.assertRaises(ValueError):
            launcher.check_environment(
                CARDS, {"one": {"versions": {"torch": "new"}}}, report["runs"]
            )
        with self.assertRaises(ValueError):
            verify32.check_workers(
                report, {"one": dict(rows["one"], started="2026-12-13T23:59:59+00:00")}
            )
        self.assertFalse(verify32.same({"f": 42.0}, {"f": 42}))
        self.assertTrue(verify32.same({"f": [1.0]}, {"f": [1.0 + 1.0e-12]}))

    def test_timing_quantiles_and_memory(self):
        trial = next(iter(b.stage_jobs(0, {}).values()))
        timing = record(dict(trial, stage=3))["report"]["native_timing"]
        timing["native8"].update(ms=[1.0, 2.0, 3.0, 4.0], p95_ms=3.85)
        b.check_timing(timing)
        for key, value in (
            ("p95_ms", 3.8),
            ("p50_ms", 2.0),
            ("warmup", 0),
            ("peak_allocated_bytes", 300),
        ):
            altered = deepcopy(timing)
            altered["native8"][key] = value
            with self.assertRaises(ValueError):
                b.check_timing(altered)

    def test_partial_run_retry_and_resume_through_all_four_stages(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp)
            root = parent / "work"
            root.mkdir()
            app = parent / b.APP
            identity = pack32.build(app)
            args = SimpleNamespace(
                work=root,
                kit09=parent / "kit09",
                datasets=parent / "cache",
                command="run",
                cpu_check=False,
                offline=True,
            )
            attempts = []

            def execute(app, args, identity, name, uid, work, fd):
                if name in {"train", "val"}:
                    return
                attempts.append(name)
                if name == "screen-p001-42" and attempts.count(name) == 1:
                    raise RuntimeError("single interrupted worker")
                record(read(work / "spec.json"), identity, uid, work)

            def prepare(work, cache, split, offline):
                if split == "val":
                    raise OSError("fixture has no validation")

            with (
                patch.object(launcher, "check_inputs"),
                patch.object(launcher, "probes", return_value=CARDS),
                patch.object(launcher, "archive"),
                patch.object(launcher, "now", return_value=WHEN),
                patch.object(launcher, "invoke", side_effect=execute),
                patch.object(launch31, "still_idle", return_value=True),
                patch.object(
                    launch31.time, "sleep", side_effect=lambda _: sleep(0.002)
                ),
                patch.object(
                    launcher.shutil,
                    "disk_usage",
                    return_value=SimpleNamespace(free=20 * 2**30),
                ),
                redirect_stdout(StringIO()),
            ):
                with (
                    patch.object(launcher, "prepare", side_effect=prepare),
                    self.assertRaises(SystemExit) as exc,
                ):
                    launcher.supervise(args, app, -1)
                self.assertEqual(exc.exception.code, 2)
                partial, rows, _ = b.unpack(root / b.RESULT, identity)
                self.assertEqual(
                    (len(rows), partial["status"], set(partial["failed"])),
                    (164, "PARTIAL", {"val"}),
                )
                with patch.object(launcher, "prepare"):
                    launcher.supervise(args, app, -1)
                    launcher.supervise(args, app, -1)
                self.assertEqual(len(attempts), b.COUNT + 1)
            packet = root / b.RESULT
            self.assertLessEqual(packet.stat().st_size, b.MAIL)
            self.assertLess(b.STORED_BOUND, b.MAIL)
            receipt, rows, files = b.unpack(packet, identity)
            self.assertEqual(
                (len(rows), receipt["status"], len(receipt["models"])), (167, "PASS", 3)
            )
            self.assertTrue(all(not name.endswith(".pt") for name in files))
            self.assertEqual(verify32.check_workers(receipt, rows), ENV)
            with self.assertRaises(ValueError):
                b.unpack(packet, "changed")
            with ZipFile(packet, "a") as z:
                z.writestr("../bad", b"unlisted")
            with self.assertRaises(ValueError):
                b.unpack(packet, identity)
            (root / "jobs/screen-p010-42/model.pt").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                launcher.resume(root, identity)
