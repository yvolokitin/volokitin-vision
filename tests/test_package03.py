import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from tools import package03


class PortableKitTests(unittest.TestCase):
    def test_standalone_suite_and_relocated_guide(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs, results = root / "inputs", root / "results"
            (inputs / "baseline02").mkdir(parents=True)
            (inputs / "baseline02/SHA256SUMS").touch()
            for _, path in package03.members(inputs, results):
                if path.is_relative_to(inputs) or path.is_relative_to(results):
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.touch()
            archive = root / "kit.zip"
            package03.package(inputs, results, archive)
            with ZipFile(archive) as kit:
                prefix = package03.KIT + "/"
                names = {p.removeprefix(prefix) for p in kit.namelist()}
                tests = {p for p in names if p.startswith("tests/")}
                self.assertEqual(len(tests), 15)
                self.assertIn("tests/test_study03.py", tests)
                self.assertTrue({"requirements.txt", "requirements-train.txt", "tools/package03.py",
                                 "tools/audit_okutama.py", "experiments/pilot03/kit-readme.md.in"} <= names)
                self.assertNotIn("tests/test_carmap.py", tests)
                self.assertNotIn("tools/pilot05_queue.py", names)
                self.assertFalse(any("test_hires_" in p for p in tests))
                guide = kit.read(prefix + "START.md")
                for target in ("experiments/songdo-03.md", "DATASETS.md"):
                    self.assertIn(target, names)
                    self.assertIn(f"]({target})".encode(), guide)
                digest = hashlib.sha256(guide).hexdigest()
                self.assertIn(f"{digest}  START.md\n".encode(), kit.read(prefix + "SHA256SUMS"))
