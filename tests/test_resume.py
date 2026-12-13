"""Проверки докачки на небольшом локальном файле без сети и ожидания."""

import hashlib
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from vv import download


class ResumeTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.part = self.root / "train.zip.part"
        self.target = self.root / "train.zip"
        self.content = bytes(range(100))
        self.part.write_bytes(self.content[:14])
        self.enterContext(patch.dict(download.ARCHIVE_BYTES, train=len(self.content)))
        self.enterContext(patch.dict(download.MD5, train=hashlib.md5(self.content).hexdigest()))
        self.curl = self.enterContext(patch("vv.download.subprocess.run"))
        self.sleep = self.enterContext(patch("vv.download.time.sleep"))

    def test_partial_transfer_resumes_at_new_offset(self):
        offsets = []

        def transfer(cmd, *, check):
            self.assertTrue(check)
            self.assertEqual(cmd[cmd.index("--continue-at") + 1], "-")
            path = Path(cmd[cmd.index("--output") + 1])
            self.assertEqual(path, self.part)
            start = path.stat().st_size
            offsets.append(start)
            with path.open("ab") as stream:
                stream.write(self.content[start:start + 50])
            if start == 14:
                raise subprocess.CalledProcessError(18, cmd)

        self.curl.side_effect = transfer
        self.assertEqual(download._archive(self.root, "train"), self.target)
        self.assertEqual(offsets, [14, 64])
        self.sleep.assert_called_once()
        self.assertEqual(self.target.read_bytes(), self.content)
        self.assertFalse(self.part.exists())

    def test_complete_part_verified_offline(self):
        self.part.write_bytes(self.content)
        download._archive(self.root, "train")
        self.curl.assert_not_called()
        self.assertEqual(self.target.read_bytes(), self.content)

    def test_complete_but_corrupt_or_oversized_part_preserved(self):
        for invalid in (self.content[::-1], self.content + b"!"):
            with self.subTest(length=len(invalid)):
                self.part.write_bytes(invalid)
                with self.assertRaises(ValueError):
                    download._archive(self.root, "train")
                self.curl.assert_not_called()
                self.assertEqual(self.part.read_bytes(), invalid)
                self.assertFalse(self.target.exists())

    def test_error_after_final_byte_still_checks_md5(self):
        def transfer(*args, **kwargs):
            self.part.write_bytes(self.content[::-1])
            raise subprocess.CalledProcessError(18, "curl")

        self.curl.side_effect = transfer
        with self.assertRaisesRegex(ValueError, "MD5"):
            download._archive(self.root, "train")
        self.curl.assert_called_once()
        self.sleep.assert_not_called()
        self.assertFalse(self.target.exists())

    def test_retries_bounded_even_with_slow_progress(self):
        def transfer(*args, **kwargs):
            with self.part.open("ab") as stream:
                stream.write(b".")
            raise subprocess.CalledProcessError(18, "curl")

        self.curl.side_effect = transfer
        with patch.object(download, "MAX_ATTEMPTS", 3), self.assertRaises(subprocess.CalledProcessError):
            download._archive(self.root, "train")
        self.assertEqual(self.curl.call_count, 3)
        self.assertEqual(self.sleep.call_count, 2)
        self.assertEqual(self.part.read_bytes(), self.content[:14] + b"...")
        self.assertFalse(self.target.exists())

    def test_no_progress_or_resume_rejected(self):
        for code, tries in [(18, download.MAX_STALLS), (33, 1), (23, 1)]:
            with self.subTest(code=code):
                self.curl.reset_mock()
                self.sleep.reset_mock()
                self.curl.side_effect = subprocess.CalledProcessError(code, "curl")
                with self.assertRaises(subprocess.CalledProcessError):
                    download._archive(self.root, "train")
                self.assertEqual(self.curl.call_count, tries)
                self.assertEqual(self.sleep.call_count, tries - 1)
                self.assertEqual(self.part.read_bytes(), self.content[:14])
                self.assertFalse(self.target.exists())
