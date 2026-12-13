"""Synthetic deflated JPEGs and stubbed HTTP responses. No network or dataset."""
import hashlib
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image

from vv import data03


class RestoreTests(unittest.TestCase):
    def setUp(self):
        self.data = Path(self.enterContext(TemporaryDirectory()))
        self.root = self.data / "songdo-v2"
        self.root.mkdir()
        self.part = self.root / "train.zip.part"
        self.images = self.root / "train/images"
        self.index = self.data / "index.json"
        self.fetch = self.enterContext(patch.object(data03, "urlopen", side_effect=AssertionError))
        self.sleep = self.enterContext(patch.object(data03, "sleep"))
        raw = BytesIO()
        self.rows, self.jpegs = [], {}
        with ZipFile(raw, "w", compression=ZIP_DEFLATED) as archive:
            for i in [3, 5, 1]:
                name = f"{i:05}.jpg"
                buf = BytesIO()
                Image.new("RGB", (48, 64), (0, i*20, 0)).save(buf, "JPEG")
                jpeg = self.jpegs[name] = buf.getvalue()
                member = "train/images/" + name
                archive.writestr(member, jpeg)
                item = archive.getinfo(member)
                self.rows.append(dict(file=name, offset=item.header_offset + 30 + len(member),
                                      length=item.compress_size, size=item.file_size, crc=item.CRC,
                                      jpeg_sha256=hashlib.sha256(jpeg).hexdigest()))
        self.full = raw.getvalue()
        for r in self.rows:
            block = self.full[r["offset"]:r["offset"]+r["length"]]
            r["sha256"] = hashlib.sha256(block).hexdigest()
        self.index.write_text(json.dumps(self.rows[::-1]))

    def restore(self, fetch=False):
        return data03.restore(self.index, data=self.data, fetch=fetch)

    def response(self, first=0, last=-1, *, status=206, truncate=0):
        start = self.rows[first]["offset"]
        end = self.rows[last]["offset"] + self.rows[last]["length"]
        stream = BytesIO(self.full[start:end-truncate])
        stream.status = status
        stream.headers = {"Content-Range": f"bytes {start}-{end-1}/{data03.ARCHIVE_BYTES['train']}"}
        return stream

    def test_existing_jpeg_and_local_archives_are_read_only(self):
        self.part.write_bytes(self.full[:-22])
        self.assertEqual(self.restore(), self.images)
        self.assertEqual(self.part.read_bytes(), self.full[:-22])
        self.part.unlink()
        self.assertEqual(self.restore(fetch=True), self.images)
        self.assertEqual({p.name: p.read_bytes() for p in self.images.iterdir()}, self.jpegs)
        (self.images / "00005.jpg").unlink()
        (self.root / "train.zip").write_bytes(self.full)
        self.restore(fetch=True)
        self.assertEqual((self.images / "00005.jpg").read_bytes(), self.jpegs["00005.jpg"])
        self.fetch.assert_not_called()
        path = self.images / "00003.jpg"
        path.write_bytes(b"x" * len(path.read_bytes()))
        with self.assertRaisesRegex(ValueError, "differs"):
            self.restore(fetch=True)
        self.assertEqual(path.read_bytes(), b"x" * len(self.jpegs["00003.jpg"]))

    def test_partial_archive_then_fetch_missing_rows_together(self):
        prefix = self.full[:self.rows[1]["offset"]+4]
        self.part.write_bytes(prefix)
        with self.assertRaisesRegex(ValueError, "--fetch"):
            self.restore()
        self.fetch.assert_not_called()
        response = self.response(1)
        self.fetch.side_effect = [response]
        self.restore(fetch=True)
        self.fetch.assert_called_once()
        request = self.fetch.call_args.args[0]
        self.assertEqual(request.full_url, data03.URL)
        self.assertEqual(request.get_header("Range"),
                         f"bytes={self.rows[1]['offset']}-{self.rows[2]['offset']+self.rows[2]['length']-1}")
        self.assertEqual(self.part.read_bytes(), prefix)
        self.assertEqual({p.name: p.read_bytes() for p in self.images.iterdir()}, self.jpegs)

    def test_retry_and_resume_after_failure(self):
        limit = max(r["length"] for r in self.rows)
        self.fetch.side_effect = [self.response(0, 0), TimeoutError(), self.response(1, 1, truncate=1)]
        with patch.object(data03, "CHUNK", limit), patch.object(data03, "ATTEMPTS", 2):
            with self.assertRaisesRegex(OSError, "Truncated"):
                self.restore(fetch=True)
        self.assertEqual([p.name for p in self.images.iterdir()], ["00003.jpg"])
        self.fetch.side_effect = [HTTPError(data03.URL, 429, "busy", {"Retry-After": "6"}, None),
                                  self.response(1)]
        self.restore(fetch=True)
        self.sleep.assert_called_with(6)
        self.assertEqual({p.name: p.read_bytes() for p in self.images.iterdir()}, self.jpegs)
        self.assertFalse(self.part.exists())

    def test_refuse_wrong_range_without_reading_archive(self):
        for response in (self.response(status=200), self.response(first=1)):
            response.read = lambda n: self.fail("Unexpected response body read")
            self.fetch.side_effect = [response]
            with self.assertRaisesRegex(ValueError, "range"):
                self.restore(fetch=True)
            self.assertFalse(list(self.images.iterdir()))

    def test_refuse_untrusted_index_and_bad_checksums(self):
        first = self.rows[0]
        for change in (dict(file="../00003.jpg"), dict(offset=-1), dict(crc=None),
                       dict(length=0), dict(jpeg_sha256=None), dict(sha256="wrong")):
            self.index.write_text(json.dumps([dict(first, **change)]))
            with self.assertRaisesRegex(ValueError, "index"):
                self.restore(fetch=True)
        self.part.write_bytes(self.full)
        for change in (dict(jpeg_sha256="0"*64), dict(sha256="0"*64), dict(crc=0)):
            self.index.write_text(json.dumps([dict(first, **change)]))
            with self.assertRaises(ValueError):
                self.restore(fetch=True)
            self.assertFalse(list(self.images.iterdir()))
        self.assertEqual(self.part.read_bytes(), self.full)
        self.fetch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
