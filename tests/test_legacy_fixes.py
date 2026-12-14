"""Regression tests for the isolated historical workflows."""
from contextlib import redirect_stdout
import hashlib
import io
import os
from pathlib import Path
import posixpath
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from tools import audit_songdo, package03, stage04
from tools.record_tables04 import table
from volokitin_vision.models import carmap
from vv import freeze04b, index03, report


class LegacyChecks(unittest.TestCase):
    def setUp(self):
        self.temp = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_interrupted_stage_can_be_retried_without_clobbering_a_run(self):
        dest = self.temp / "trial"

        def partial(out, fail):
            out.mkdir()
            (out / "record").write_text("ok")
            if fail:
                raise ValueError("incomplete")

        with self.assertRaisesRegex(ValueError, "incomplete"):
            stage04._stage(partial, dest, True)
        self.assertEqual(list(self.temp.iterdir()), [])
        stage04._stage(partial, dest, False)
        with self.assertRaises(FileExistsError):
            stage04._stage(partial, dest, False)
        self.assertEqual((dest / "record").read_text(), "ok")

    def test_checkout_commands_do_not_create_status_or_lock_files(self):
        # A temporary checkout gives the old, erroneous ROOT a disposable parent.
        checkout = self.temp / "checkout"
        shutil.copytree(package03.ROOT / "vv", checkout / "vv")
        for module in ("run04", "run04b", "cross04b", "replay04b"):
            with self.subTest(module=module):
                proc = subprocess.run([sys.executable, "-B", "-m", "vv." + module],
                                      cwd=checkout, capture_output=True, text=True)
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn("isolated Pilot 04 run", proc.stderr)
                self.assertEqual(list(self.temp.iterdir()), [checkout])

    def test_missing_opencv_and_wheel_config_have_actionable_messages(self):
        cases = [
            (["-c", 'import runpy,sys; sys.modules["cv2"]=None; '
              'runpy.run_module("vv.split03",run_name="__main__")',
              "--index", "missing", "--out", "missing"], "[legacy]"),
            (["-m", "vv.pilot03", "--inputs", "missing", "--out", "new", "--device", "cpu"],
             "--config"),
        ]
        for options, message in cases:
            with self.subTest(message=message):
                env = dict(os.environ, PYTHONPATH=str(package03.ROOT))
                proc = subprocess.run([sys.executable, "-B", *options], cwd=self.temp, env=env,
                                      capture_output=True, text=True)
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn(message, proc.stderr)
                self.assertNotIn("Traceback", proc.stderr)

    def test_relocated_inputs_must_match_unambiguously(self):
        relative = "songdo-v2/train/images/00041.jpg"
        hashes = {"old/data/" + relative: "original", "old/data/README.md": "first",
                  "other/README.md": "second"}
        paths = [self.temp / "README.md", self.temp / relative]
        self.assertEqual(freeze04b.original_hashes(hashes, paths, self.temp)[paths[0]], "first")
        hashes["other/" + relative] = "different"
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            freeze04b.original_hashes(hashes, paths, self.temp)

    def test_read_only_checker_never_rewrites_mismatched_results(self):
        path = self.temp / "summary.csv"
        rows = [dict(method="grid", tp=5)]
        with self.assertRaises(FileNotFoundError):
            table(path, rows)
        table(path, rows, write=True)
        stat = path.stat()
        table(path, rows)
        with self.assertRaisesRegex(ValueError, "differs"):
            table(path, [dict(method="grid", tp=6)])
        self.assertEqual(path.stat().st_mtime_ns, stat.st_mtime_ns)
        self.assertEqual(path.read_bytes(), b"method,tp\ngrid,5\n")

    def test_frozen_sources_are_complete(self):
        for version in ("04", "04b", "04c"):
            sources = dict(stage04.sources(version))
            self.assertIn("bench.py", sources)
            self.assertIn("vv/inference04.py", sources)
            self.assertEqual("vv/fast04c.py" in sources, version == "04c")
            self.assertEqual("vv/inference04b.py" in sources, version != "04")
        self.assertEqual(index03.INDEX_SHA256, stage04.PROOF["inputs"]["pilot03/index1000.json"])
        self.assertEqual(carmap.SELECTOR_SHA256, stage04.PROOF["inputs"][stage04.SELECTOR])
        bad = self.temp / "train.part"
        bad.write_bytes(b"truncated")
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            index03.build([bad])

    def test_prior_overlap_uses_components_even_for_new_ids(self):
        split = dict(components={"1": 8, "2": 8, "3": 9}, evaluation=[2, 3],
                     previous={"pilot": [1]})
        self.assertEqual(audit_songdo.previous_views(split), {"pilot": 1})
        values = audit_songdo.comparison(np.array([2., 4.]), np.array([1., 2.]))
        self.assertEqual(values["speedup_ci"], [2., 2.])
        self.assertEqual(values["frames_2x"], 2)

    def test_archive_root_name_can_change_but_member_bytes_cannot(self):
        def payload(root, value):
            data = io.BytesIO()
            with ZipFile(data, "w") as archive:
                for i in range(32):
                    archive.writestr(f"{root}/data/{i}", value)
            return data.getvalue()

        digest = hashlib.sha256()
        for i in range(32):
            digest.update(f"data/{i}".encode() + b"\0")
            digest.update(hashlib.sha256(b"original").digest())
        with patch.object(carmap, "_MEMBER_SHA256", digest.hexdigest()):
            self.assertTrue(carmap._original_members(payload("other", b"original")))
            self.assertFalse(carmap._original_members(payload("other", b"modified")))

    def test_legacy_overlay_accepts_numeric_origins_only(self):
        self.assertTrue(report._valid_origins([(0, 0), (2816, 1136)], 3840, 2160, 1024))
        for bad in ([("0", 1)], [(1, 2, 3)], [(-1, 0)], [(False, 0)], [(2817, 0)]):
            self.assertFalse(report._valid_origins(bad, 3840, 2160, 1024))

    def test_standalone_kit_closes_local_markdown_links(self):
        inputs, results = self.temp / "inputs", self.temp / "results"
        (inputs / "baseline02").mkdir(parents=True)
        (inputs / "baseline02/SHA256SUMS").touch()
        for _, path in package03.members(inputs, results):
            if path.is_relative_to(self.temp):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
        dest = self.temp / "pilot03.zip"
        with redirect_stdout(io.StringIO()):
            package03.package(inputs, results, dest)
        with ZipFile(dest) as archive:
            for name in archive.namelist():
                self.assertNotRegex(name, r"04b?\.(py|html|md)$")
                if name.endswith(".md"):
                    for link in re.findall(r"\]\(([^)]+)\)", archive.read(name).decode()):
                        if "://" in link or link.startswith("#"):
                            continue
                        target = posixpath.normpath(posixpath.join(posixpath.dirname(name), link))
                        self.assertIn(target, archive.namelist(), f"{name}: {link}")
