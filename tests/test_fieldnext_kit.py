"""Stage boundaries, replay identity and recovery, without CUDA or network access."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

from tools import fieldnext_kit as kit
from tools import fieldnext_launch as launch
from tools import fieldnext_split as split
from tools import fieldnext_verify as verify
from tools import pack_cocolab
from tools.field_runtime import read, save, sha

IDENTITY = "a" * 64


def dummy(name, score):
    phase, variant = kit.job_key(name)
    final = phase == "final"
    paths = {"portable.pt", "predictions.jsonl", f"VV-COCO-{variant}.zip"}
    if final:
        paths.add(f"VV-COCO-{variant}.bin")
    files = {p: pack_cocolab.digest(p.encode()) for p in paths}
    report = {
        "split": "val2017" if final else "train2017-holdout",
        "frames": 5000 if final else 2500,
        "labels_sha256": pack_cocolab.LABELS if final else split.TRAIN_SHA256,
        "selection_sha256": None if final else split.SELECTION_SHA256,
        "category": "COCO-80",
        "maxDets": 100,
        "device": "cuda",
        "recipe": kit.RECIPES["fast"],
        "checkpoint_sha256": files["portable.pt"],
        "predictions_sha256": files["predictions.jsonl"],
        "metrics": dict.fromkeys(verify.METRICS, score),
    }
    transport = (
        {
            "packed_sha256": files[f"VV-COCO-{variant}.bin"],
            "predictions_sha256": files["predictions.jsonl"],
            "frames": 5000,
            "detections": 1,
            "packed_bytes": 25059,
        }
        if final
        else None
    )
    return {
        "job": name,
        "kit_sha256": IDENTITY,
        "evaluation": report,
        "files": files,
        "trial_id": kit.trial_id(IDENTITY, (phase, variant)),
        "checkpoint_step": 226000 + kit.STEPS[phase],
        "parameters": 9838084,
        "speed": {"frames": 256},
        "versions": {"pycocotools": "2.0.11"},
        "transport": transport,
    }


def emit(folder, name, score):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "fit").mkdir()
    row = dummy(name, score)
    for filename in row["files"]:
        (folder / filename).write_bytes(filename.encode())
    steps = kit.STEPS[kit.job_key(name)[0]]
    for key, filename in (
        ("speed_sha256", "speed.json"),
        ("options_sha256", "fit/options.json"),
        ("log_sha256", "fit/loss.jsonl"),
        ("source_sha256", f"fit/step-{steps}.pt"),
    ):
        (folder / filename).write_bytes(b"{}")
        row[key] = sha(folder / filename)
    save(folder / "complete.json", row)


class KitBuilderTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.parent = root / "parent.zip"
        self.evaluator = root / "pycocotools.whl"
        self.lab = root / "lab.zip"
        self.wheel = root / "field.whl"
        self.output = root / "kit.zip"
        self.parent.write_bytes(b"frozen parent")
        self.evaluator.write_bytes(b"evaluator fixture")
        pack_cocolab.archive(self.lab, {"evaluator.whl": self.evaluator.read_bytes()})
        self.enterContext(patch.object(kit, "PARENT", sha(self.parent)))
        self.enterContext(patch.object(kit, "LAB", sha(self.lab)))
        self.enterContext(patch.object(pack_cocolab, "COCO_WHEEL", sha(self.evaluator)))
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.enterContext(contextlib.redirect_stderr(io.StringIO()))
        self.args = [
            "--parent",
            str(self.parent),
            "--wheel",
            str(self.wheel),
            "--output",
            str(self.output),
        ]

    def test_public_and_archived_evaluator_build_identical_kits(self):
        src = kit.ROOT / "src"
        pack_cocolab.archive(
            self.wheel,
            {
                path.relative_to(src).as_posix(): path.read_bytes()
                for path in (src / "volokitin_vision").rglob("*.py")
                if "carmap" not in path.parts
            },
        )
        kit.main([*self.args, "--evaluator", str(self.evaluator)])
        with ZipFile(self.output) as built:
            self.assertEqual(built.read("evaluator.whl"), self.evaluator.read_bytes())
        archived = self.output.with_name("archived.zip")
        kit.build(self.parent, self.lab, self.wheel, archived)
        self.assertEqual(kit.check(self.output), kit.check(archived))

    def test_evaluator_source_is_exclusive_and_required(self):
        both = ["--lab", str(self.lab), "--evaluator", str(self.evaluator)]
        for options in ([], both):
            with self.assertRaises(SystemExit) as exc:
                kit.main([*self.args, *options])
            self.assertEqual(exc.exception.code, 2)
        self.assertFalse(self.output.exists())

    def test_reject_changed_wheel_and_lab_before_output(self):
        self.evaluator.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "pycocotools wheel SHA-256"):
            kit.main([*self.args, "--evaluator", str(self.evaluator)])
        self.lab.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "original COCO Lab kit"):
            kit.main([*self.args, "--lab", str(self.lab)])
        self.assertFalse(self.output.exists())

    def test_public_evaluator_still_requires_pinned_parent(self):
        self.parent.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Wide-Rank"):
            kit.main([*self.args, "--evaluator", str(self.evaluator)])
        self.assertFalse(self.output.exists())


class NextTests(unittest.TestCase):
    def setUp(self):
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.rows = {n: dummy(n, 25) for n in kit.SCREEN}
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.enterContext(contextlib.redirect_stderr(io.StringIO()))

    def test_lock_selection_before_validation(self):
        self.rows["screen-tiny"] = dummy("screen-tiny", 29)
        self.rows["screen-base"] = dummy("screen-base", 1)
        selection = kit.select(self.rows)
        self.assertEqual(selection["primary"], "final-tiny")
        self.assertEqual(
            selection["finalists"],
            ["final-base", "final-tiny", "final-dynamic", "final-fusion"],
        )
        self.assertEqual(kit.select(dict(reversed(list(self.rows.items())))), selection)
        self.rows["screen-base"] = dummy("screen-base", 30)
        self.assertEqual(kit.select(self.rows)["primary"], "final-base")
        self.rows["final-base"] = dummy("final-base", 90)
        with self.assertRaises(ValueError):
            kit.select(self.rows)

    def test_reject_incomplete_or_leaking_screen(self):
        name = kit.SCREEN[0]
        self.rows.pop(name)
        with self.assertRaises(ValueError):
            kit.select(self.rows)
        for key, value in (
            ("split", "val2017"),
            ("frames", 5000),
            ("metrics", {"AP": float("nan")}),
        ):
            self.rows[name] = dummy(name, 15)
            self.rows[name]["evaluation"][key] = value
            with self.assertRaises(ValueError):
                kit.select(self.rows)
        for key in ("labels_sha256", "selection_sha256", "checkpoint_sha256"):
            row = dummy(name, 15)
            row["evaluation"][key] = "x"
            with self.assertRaises(ValueError):
                verify.validate_row(row, name, IDENTITY)

    def test_cache_preference_read_only_status(self):
        self.assertEqual(launch.default_cache(self.work), self.work / "vv-datasets")
        prior = self.work / "vv-coco-lab"
        for name in ("train2017", "val2017", "annotations"):
            (prior / "coco2017" / name).mkdir(parents=True)
        self.assertEqual(launch.default_cache(self.work), prior)
        launch.status(self.work / "absent")
        self.assertFalse((self.work / "absent").exists())

    def test_complete_recovery_and_full_delivery(self):
        args = SimpleNamespace(
            gpus="auto", cache=self.work, offline=True, command="run"
        )
        cards = {"0": {"uuid": "dummy"}}
        events = []

        def execute(app, root, folder, uid, name, identity, fd):
            if name.startswith("final"):
                self.assertEqual(
                    read(root / "selection.json")["primary"], "final-fusion"
                )
            score = {"screen-fusion": 32, "final-base": 59}.get(name, 29)
            events.append(name)
            emit(folder, name, score)

        def run():
            return launch.supervise(Path("app"), self.work, args, None)

        for obj, target, val in (
            (kit, "check", IDENTITY),
            (launch.platform, "system", "Linux"),
            (launch.platform, "machine", "x86_64"),
            (launch, "preflight", cards),
            (launch.cocolab_data, "prepare", self.work),
            (launch.shutil, "disk_usage", SimpleNamespace(free=2**40)),
        ):
            self.enterContext(patch.object(obj, target, return_value=val))
        self.enterContext(patch.object(launch.sys, "version_info", (3, 12, 1)))
        self.enterContext(patch.object(launch, "invoke", side_effect=execute))
        self.enterContext(patch("tools.field_runtime.still_idle", return_value=True))
        self.enterContext(patch("tools.field_runtime.time.sleep", return_value=None))
        self.assertIsNone(run())
        self.assertEqual(len(events), 12)
        self.assertEqual(read(self.work / "status.json")["status"], "PASS")
        launch.status(self.work)
        self.assertEqual((self.work / kit.MODEL).read_bytes(), b"VV-COCO-fusion.zip")
        self.assertIsNone(run())
        self.assertEqual(len(events), 12)
        with self.assertRaises(ValueError):
            verify.read_results((self.work / kit.RESULT).read_bytes(), "b" * 64)
        (self.work / "jobs" / "final-base" / "portable.pt").write_bytes(b"changed")
        self.assertEqual(run(), 1)
        self.assertEqual(read(self.work / "status.json")["status"], "ERROR")

    def test_differing_kit_cannot_reuse_work(self):
        save(self.work / "kit.sha256.json", IDENTITY)
        with (
            patch.object(kit, "check", return_value="b" * 64),
            self.assertRaises(ValueError),
        ):
            launch.supervise(Path("app"), self.work, None, None)
