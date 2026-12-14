"""Private staging, normal public permissions and atomic no-clobber publication."""
from pathlib import Path
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from volokitin_vision.export.files import stage_outputs


class OutputPermissionTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    @unittest.skipUnless(os.name == "posix", "POSIX file modes")
    def test_public_modes_follow_umask_in_isolated_processes(self):
        for mask in (0o022, 0o027, 0o002, 0o077):
            with self.subTest(mask=mask):
                dest = self.root / str(mask)
                # The child starts with the given umask. The caller's never changes.
                subprocess.run([sys.executable, "-c", """
from pathlib import Path
import sys
from volokitin_vision.export.files import stage_outputs
d = Path(sys.argv[1])
with stage_outputs(json=d/'a.json', coco=d/'b.json', overlay=d/'c.png') as files:
    for key, path in files.items():
        path.write_text(key)
""", str(dest)], check=True, umask=mask)
                outputs = {"a.json": "json", "b.json": "coco", "c.png": "overlay"}
                self.assertEqual({p.name for p in dest.iterdir()}, set(outputs))
                for name, value in outputs.items():
                    path = dest / name
                    self.assertEqual(path.read_text(), value)
                    self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o666 & ~mask)

    @unittest.skipUnless(os.name == "posix", "unlink an open probe")
    def test_probe_never_shares_a_staged_payload(self):
        target = self.root / "result.json"
        link = os.link
        held = []

        def observe(src, dest):
            link(src, dest)
            if dest != target:
                self.assertEqual(dest.parent, src.parent)
                self.assertEqual(dest.parent.parent, self.root)
                held.append(self.enterContext(dest.open("rb")))

        with patch("volokitin_vision.export.files.os.link", side_effect=observe):
            with stage_outputs(json=target) as files:
                temp = files["json"]
                self.assertEqual(temp.parent.parent, self.root)
                self.assertEqual(stat.S_IMODE(temp.parent.stat().st_mode) & 0o077, 0)
                self.assertEqual(len(held), 1)
                temp.write_text("completed")
                self.assertFalse(target.exists())
                self.assertEqual(held[0].read(), b"")
        self.assertEqual(target.read_text(), "completed")
        self.assertEqual(list(self.root.iterdir()), [target])

    def test_incompatible_filesystem_fails_before_work_starts(self):
        with patch("volokitin_vision.export.files.os.link", side_effect=OSError("unsupported")):
            with self.assertRaisesRegex(OSError, "hard links"):
                with stage_outputs(json=self.root / "result.json"):
                    self.fail("entered inference with no hard-link support")
        self.assertEqual(list(self.root.iterdir()), [])

    def test_same_targets_in_reverse_order_contend_for_the_same_first_name(self):
        first, second = self.root / "a.json", self.root / "b.json"
        link = os.link
        published = []

        def observe(src, dest):
            if dest.parent == self.root:
                published.append(dest)
            link(src, dest)

        with patch("volokitin_vision.export.files.os.link", side_effect=observe):
            with stage_outputs(coco=second, json=first) as files:
                files["json"].write_text("one")
                files["coco"].write_text("two")
        self.assertEqual(published, [first, second])

    def test_publication_failure_preserves_racing_output(self):
        first, second = self.root / "a.json", self.root / "b.json"
        with self.assertRaises(FileExistsError):
            with stage_outputs(json=first, coco=second) as paths:
                paths["json"].write_text("one")
                paths["coco"].write_text("two")
                second.write_text("other writer")
        self.assertEqual(list(self.root.iterdir()), [second])
        self.assertEqual(second.read_text(), "other writer")

    def test_failure_between_links_never_deletes_another_writers_replacement(self):
        first, second = self.root / "a.json", self.root / "b.json"
        link = os.link

        def race(src, dest):
            if dest == second:
                self.assertEqual(first.read_text(), "one")
                first.unlink()
                first.write_text("replacement")
                second.write_text("other writer")
            link(src, dest)

        with patch("volokitin_vision.export.files.os.link", side_effect=race):
            with self.assertRaises(FileExistsError):
                with stage_outputs(json=first, coco=second) as paths:
                    paths["json"].write_text("one")
                    paths["coco"].write_text("two")
        self.assertEqual(first.read_text(), "replacement")
        self.assertEqual(second.read_text(), "other writer")
