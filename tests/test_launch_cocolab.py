"""COCO Lab supervision with fake cards and a real private queue and result ZIP."""

import fcntl
import json
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

from tools import field_runtime
from tools import launch_cocolab as lab
from tools import pack_cocolab as kit
from tools.field_runtime import read, save, sha

IDENTITY = "a" * 64
CARDS = {"0": ("GPU-first", "driver"), "1": ("GPU-second", "driver")}


def fake_trial(folder, job, uid):
    """Emit complete, consistently bound metadata and tiny dummy files."""
    (folder / "fit").mkdir(parents=True, exist_ok=True)
    names = (
        f"VV-COCO-{job}.zip",
        f"VV-COCO-{job}.bin",
        "portable.pt",
        "predictions.jsonl",
    )
    step = f"fit/step-{kit.STEPS}.pt"
    for file in (*names, step, "fit/loss.jsonl", "speed.json", "fit/options.json"):
        (folder / file).write_bytes((job + "/" + file).encode())
    files = {n: sha(folder / n) for n in names}
    metrics = "AP AP50 AP75 AP_S AP_M AP_L AR1 AR10 AR100 AR_S AR_M AR_L"
    row = {
        "job": job,
        "uuid": uid,
        "kit_sha256": IDENTITY,
        "trial_id": kit.trial_id(IDENTITY, job),
        "parameters": 9_838_084 if kit.JOBS[job][0] else 9_580_431,
        "checkpoint_step": 76000 + kit.STEPS,
        "files": files,
        "source_sha256": sha(folder / step),
        "speed_sha256": sha(folder / "speed.json"),
        "options_sha256": sha(folder / "fit/options.json"),
        "versions": {"pycocotools": "2.0.11"},
        "speed": {"frames": 256},
        "evaluation": {
            "device": "cuda",
            "recipe": kit.RECIPES["fast"],
            "category": "COCO-80",
            "maxDets": 100,
            "frames": 5000,
            "labels_sha256": kit.LABELS,
            "predictions_sha256": files["predictions.jsonl"],
            "checkpoint_sha256": files["portable.pt"],
            "metrics": dict.fromkeys(metrics.split(), 1.25),
        },
        "transport": {
            "frames": 5000,
            "detections": 1,
            "packed_bytes": 25059,
            "predictions_sha256": files["predictions.jsonl"],
            "packed_sha256": files[f"VV-COCO-{job}.bin"],
        },
    }
    save(folder / "complete.json", row)
    return row


class StationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.app = self.root.parent / "stub.zip"
        self.args = SimpleNamespace(
            command="run", cache=self.root / "cache", offline=True, gpus="auto"
        )

    def test_followup_requires_released_lock_complete_queue_and_intact_return(self):
        previous = self.root / "previous"
        previous.mkdir()
        path = previous / "VV-Field-Lab-results.zip"
        path.write_bytes(b"return")
        status = previous / "status.json"
        row = {
            "status": "PASS",
            "done": [str(i) for i in range(214)],
            "failed": {},
            "active": {},
            "result_sha256": sha(path),
        }
        save(status, row)
        with (previous / "run.lock").open("a") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            self.assertFalse(lab.field_lab_finished(previous))
        self.assertTrue(lab.field_lab_finished(previous))
        for bad in (
            {"status": "PARTIAL"},
            {"status": "RUNNING"},
            {"done": ["duplicate"] * 214},
            {"failed": {"last": "no result"}},
            {"active": {"0": "training"}},
        ):
            save(status, {**row, **bad})
            with self.assertRaises(RuntimeError):
                lab.field_lab_finished(previous)
        save(status, row)
        path.write_bytes(b"changed")
        with self.assertRaises(RuntimeError):
            lab.field_lab_finished(previous)

    def test_detached_wait_does_not_take_a_gpu_or_start_preparation(self):
        self.args.command = "after-field-lab"
        with (
            patch.object(kit, "check", return_value=IDENTITY),
            patch.object(lab.platform, "system", return_value="Linux"),
            patch.object(lab.platform, "machine", return_value="x86_64"),
            patch.object(lab.sys, "version_info", (3, 12)),
            patch.object(lab, "field_lab_finished", return_value=False),
            patch.object(lab, "detach", return_value=False) as detach,
            patch.object(lab, "preflight") as preflight,
            patch.object(lab.cocolab_data, "prepare") as prepare,
        ):
            lab.supervise(self.app, self.root, self.args, 47)
        detach.assert_called_once_with(self.root)
        preflight.assert_not_called()
        prepare.assert_not_called()
        self.assertEqual(
            read(self.root / "status.json")["stage"], "waiting for Field Lab"
        )

    def test_invoke_isolated_interpreter_per_card_and_passes_lock(self):
        def fake_process(cmd, *, cwd, env, pass_fds, **kwargs):
            self.assertEqual(cmd[1:4], ["-I", "-B", "-u"])
            self.assertEqual(cmd[4], str(self.app))
            self.assertEqual(cmd[-1], IDENTITY)
            self.assertEqual(pass_fds, (47,))
            uid = CARDS[cwd.name][0]
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], uid)
            self.assertEqual(env["HF_HUB_OFFLINE"], "1")
            self.assertNotIn("PYTHONPATH", env)
            save(
                cwd / "probe.json",
                {
                    "uuid": uid,
                    "versions": {},
                    "kit_sha256": IDENTITY,
                    "probe": {"loss": [0.5, 0.3]},
                },
            )
            return SimpleNamespace(returncode=0)

        with (
            patch.object(lab, "available", return_value=CARDS),
            patch.object(lab.subprocess, "run", side_effect=fake_process) as run,
            redirect_stdout(StringIO()),
        ):
            cards = lab.preflight(self.app, self.root, IDENTITY, "0,1", 47)
        self.assertEqual(run.call_count, 2)
        self.assertEqual({i: (v["uuid"], v["driver"]) for i, v in cards.items()}, CARDS)

    def test_worker_nonzero_exit_reports_log_tail(self):
        def crash(*args, stdout, **kwargs):
            stdout.write(b"not shown" + b"-" * 3000 + b"\nCUDA fixture failed\n")
            return SimpleNamespace(returncode=1)

        with (
            patch.object(lab.subprocess, "run", side_effect=crash),
            redirect_stdout(StringIO()),
            self.assertRaisesRegex(RuntimeError, "CUDA fixture failed") as error,
        ):
            lab.invoke(
                self.app, self.root, self.root / "job", "GPU-id", "base", IDENTITY, 17
            )
        self.assertNotIn("not shown", str(error.exception))

    def test_active_lock_blocks_a_second_launch_and_detects_interruption(self):
        lock = self.root / "run.lock"
        save(
            self.root / "status.json",
            {
                "status": "RUNNING",
                "stage": "COCO-80",
                "active": {},
                "done": [],
                "failed": {},
                "at": "then",
            },
        )
        with lock.open("a") as owner:
            fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with (
                patch.object(sys, "argv", [str(self.app), "--work", str(self.root)]),
                patch.object(lab, "supervise") as supervise,
                redirect_stderr(StringIO()) as errors,
                self.assertRaises(SystemExit),
            ):
                lab.main()
            supervise.assert_not_called()
            self.assertIn("already running", errors.getvalue())
            with redirect_stdout(StringIO()) as out:
                lab.status(self.root)
            self.assertIn("RUNNING", out.getvalue())
        with redirect_stdout(StringIO()) as out:
            lab.status(self.root)
        self.assertIn("INTERRUPTED", out.getvalue())
        self.assertEqual(read(self.root / "status.json")["status"], "RUNNING")

    def test_progress_resets_rate_on_resume_and_ignores_partial_writes(self):
        path = self.root / "fit" / "loss.jsonl"
        path.parent.mkdir()
        self.assertIn("preparing", lab.progress(self.root))

        def loss(step, seconds):
            return json.dumps({"step": step, "seconds": seconds, "loss": 1.5}) + "\n"

        path.write_text(loss(990, 123) + loss(500, 7) + loss(525, 9.5) + '{"step":')
        text = lab.progress(self.root)
        self.assertIn("525/", text)
        self.assertIn("10.00 steps/s", text)
        path.write_text(loss(kit.STEPS, 45))
        self.assertIn("scoring", lab.progress(self.root))

    def test_unrelated_directory_and_changed_kit_are_rejected(self):
        with (
            patch.object(kit, "check", return_value=IDENTITY),
            patch.object(lab, "preflight") as preflight,
        ):
            original = self.root / "keep.txt"
            original.write_text("untouched")
            with self.assertRaises(ValueError):
                lab.supervise(self.app, self.root, self.args, 47)
            save(self.root / "kit.sha256.json", "another")
            with self.assertRaises(ValueError):
                lab.supervise(self.app, self.root, self.args, 47)
            preflight.assert_not_called()
            self.assertEqual(original.read_text(), "untouched")

    def test_completed_hashes_reject_changed_data_and_weights(self):
        folder = self.root / "jobs" / "base"
        self.assertIsNone(lab.completed(folder, "base", IDENTITY))
        row = fake_trial(folder, "base", "GPU-first")
        self.assertEqual(lab.completed(folder, "base", IDENTITY), row)
        for key in (
            *row["files"],
            f"fit/step-{kit.STEPS}.pt",
            "speed.json",
            "fit/options.json",
        ):
            with self.subTest(key=key):
                original = (folder / key).read_bytes()
                (folder / key).write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    lab.completed(folder, "base", IDENTITY)
                (folder / key).write_bytes(original)

    def test_job_identity_and_protocol_are_checked_before_resume(self):
        folder = self.root / "jobs" / "rank"
        row = fake_trial(folder, "rank", "GPU-second")
        with self.assertRaises(ValueError):
            lab.completed(folder, "rank", "b" * 64)
        for section, key, wrong in (
            (None, "trial_id", kit.trial_id(IDENTITY, "base")),
            (None, "parameters", 9_838_084),
            ("evaluation", "recipe", kit.RECIPES["quality"]),
            ("evaluation", "labels_sha256", "b" * 64),
            ("transport", "predictions_sha256", "c" * 64),
            ("transport", "packed_bytes", 1),
            ("evaluation", "frames", 4999),
            ("evaluation", "metrics", {"AP": 99.0}),
        ):
            with self.subTest(key=key):
                altered = row.copy()
                if section is None:
                    altered[key] = wrong
                else:
                    altered[section] = {**row[section], key: wrong}
                save(folder / "complete.json", altered)
                with self.assertRaises(ValueError):
                    lab.completed(folder, "rank", IDENTITY)

    def test_invalid_metric_prevents_delivery_and_preserves_previous_result(self):
        save(self.root / "runs.json", [])
        for name in kit.JOBS:
            row = fake_trial(self.root / "jobs" / name, name, "GPU-first")
        path = self.root / lab.RESULT
        before = lab.deliver(self.root, IDENTITY)
        row["evaluation"]["metrics"]["AP"] = 100.01
        save(self.root / "jobs" / row["job"] / "complete.json", row)
        with self.assertRaises(ValueError):
            lab.deliver(self.root, IDENTITY)
        self.assertEqual(sha(path), before)

    def test_disk_reservation_credits_only_resumable_copies(self):
        folder = self.root / "jobs" / "base" / "fit"
        folder.mkdir(parents=True)
        initial = lab.space_needed(self.root, [])
        (folder / f"step-{kit.TRAIN['save']}.pt").write_bytes(b"fixture")
        self.assertEqual(lab.space_needed(self.root, []), initial)
        (folder / "resume.pt").touch()
        self.assertEqual(lab.space_needed(self.root, []), initial - len(b"fixture"))
        self.assertLess(
            lab.space_needed(self.root, ["base"]), initial - len(b"fixture")
        )

    def test_preflight_excludes_a_failed_auto_gpu_and_respects_explicit_indices(self):
        def probe(app, root, folder, uid, job, identity, fd):
            if uid == CARDS["0"][0]:
                raise RuntimeError("fake busy GPU")
            folder.mkdir(parents=True, exist_ok=True)
            save(
                folder / "probe.json",
                {"uuid": uid, "kit_sha256": identity, "probe": {"loss": [0.5, 0.3]}},
            )

        with (
            patch.object(lab, "available", return_value=CARDS) as available,
            patch.object(lab, "invoke", side_effect=probe),
            redirect_stdout(StringIO()),
        ):
            cards = lab.preflight(self.app, self.root, IDENTITY, "auto", 47)
            self.assertEqual(list(cards), ["1"])
            with self.assertRaises(RuntimeError):
                lab.preflight(self.app, self.root, IDENTITY, "0,1", 47)
            available.return_value = {"0": CARDS["0"]}
            with self.assertRaises(RuntimeError):
                lab.preflight(self.app, self.root, IDENTITY, "auto", 47)

    def test_queue_partial_then_resume_on_different_gpu_and_redeliver(self):
        # Mock only the hardware, training and the per-job numeric evidence.
        # Exercise the actual polling, retry, state writes and archive delivery.
        calls = []
        available = {"0": {"uuid": CARDS["0"][0]}, "1": {"uuid": CARDS["1"][0]}}

        def invoke(app, root, folder, uid, job, identity, fd):
            calls.append((job, uid))
            if job == "wide" and uid != "GPU-return":
                raise RuntimeError("interrupted")
            fake_trial(folder, job, uid)

        def run():
            return lab.supervise(self.app, self.root, self.args, 18)

        clock = SimpleNamespace(
            monotonic=time.monotonic, sleep=lambda _: time.sleep(0.001)
        )
        with (
            patch.object(kit, "check", return_value=IDENTITY),
            patch.object(
                lab,
                "platform",
                SimpleNamespace(system=lambda: "Linux", machine=lambda: "x86_64"),
            ),
            patch.object(lab, "sys", SimpleNamespace(version_info=(3, 12))),
            patch.object(lab, "preflight", return_value=available) as preflight,
            patch.object(
                lab.cocolab_data, "prepare", return_value=self.root / "data"
            ) as prepare,
            patch.object(
                lab.shutil, "disk_usage", return_value=SimpleNamespace(free=100 * 2**30)
            ),
            patch.object(field_runtime, "time", clock),
            patch.object(field_runtime, "still_idle", side_effect=lambda i, uid: i != "0"),
            patch.object(lab, "invoke", side_effect=invoke),
            redirect_stdout(StringIO()),
        ):
            self.assertEqual(run(), 1)
            partial = read(self.root / "status.json")
            self.assertEqual(partial["status"], "PARTIAL")
            self.assertEqual(set(partial["done"]), set(kit.JOBS) - {"wide"})
            self.assertEqual(list(partial["failed"]), ["wide"])
            self.assertEqual(calls.count(("wide", "GPU-second")), 2)
            self.assertEqual({uid for _, uid in calls}, {"GPU-second"})
            result = self.root / lab.RESULT
            self.assertFalse(result.exists())
            preflight.return_value = {"3": {"uuid": "GPU-return"}}
            calls.clear()
            self.assertFalse(run())
            self.assertEqual(calls, [("wide", "GPU-return")])
            self.assertEqual(read(self.root / "status.json")["status"], "PASS")
            self.assertEqual(
                read(self.root / "status.json")["result_sha256"], sha(result)
            )
            self.assertTrue(
                all(call.kwargs["offline"] for call in prepare.call_args_list)
            )
            first = result.read_bytes()
            result.unlink()
            calls.clear()
            self.assertFalse(run())
            self.assertEqual(result.read_bytes(), first)
            self.assertEqual(calls, [])
            self.assertEqual(preflight.call_count, 2)
            self.assertEqual(prepare.call_count, 2)
        with ZipFile(result) as z:
            proof = "wide-rank/VV-COCO-wide-rank.bin"
            self.assertEqual([n for n in z.namelist() if n.endswith(".bin")], [proof])
            self.assertEqual(z.read(proof), (self.root / "jobs" / proof).read_bytes())
            self.assertFalse(
                any(
                    n.endswith((".pt", ".zip", "/predictions.jsonl"))
                    for n in z.namelist()
                )
            )
            receipt = json.loads(z.read("receipt.json"))
            self.assertEqual(receipt["kit_sha256"], IDENTITY)
            self.assertEqual(
                set(receipt["files"]), set(z.namelist()) - {"receipt.json"}
            )
            for name, digest in receipt["files"].items():
                self.assertEqual(kit.digest(z.read(name)), digest)
        result.write_bytes(first + b"damage")
        with redirect_stdout(StringIO()) as out, self.assertRaises(ValueError):
            lab.status(self.root)
        self.assertNotIn("PASS", out.getvalue())

    def test_data_failure_records_error_without_scheduling(self):
        with (
            patch.object(kit, "check", return_value=IDENTITY),
            patch.object(
                lab,
                "platform",
                SimpleNamespace(system=lambda: "Linux", machine=lambda: "x86_64"),
            ),
            patch.object(lab, "sys", SimpleNamespace(version_info=(3, 12))),
            patch.object(lab, "preflight", return_value={"0": {"uuid": "fixture"}}),
            patch.object(
                lab.cocolab_data,
                "prepare",
                side_effect=FileNotFoundError("missing COCO"),
            ),
            patch.object(lab, "schedule") as queue,
            redirect_stdout(StringIO()),
            redirect_stderr(StringIO()),
        ):
            self.assertEqual(lab.supervise(self.app, self.root, self.args, 19), 1)
            queue.assert_not_called()
            status = read(self.root / "status.json")
            self.assertEqual(status["status"], "ERROR")
            self.assertIn("missing COCO", status["failed"]["supervisor"])
            self.assertFalse((self.root / lab.RESULT).exists())
