"""COCO-80 archive and cache checks. All network responses are local fixtures."""

import hashlib
import io
import stat
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from tools import cocolab_data as data


def fixture(folder, files):
    raw = io.BytesIO()
    with ZipFile(raw, "w", compression=ZIP_DEFLATED) as z:
        if folder == "annotations":
            z.writestr("annotations/captions_train2017.json", b"unrelated")
        else:
            z.mkdir(folder)
        for name, blob in files.items():
            z.writestr(f"{folder}/{name}", blob)
    packet = raw.getvalue()
    tree = hashlib.sha256()
    for name in sorted(files):
        tree.update(name.encode() + hashlib.sha256(files[name]).digest())
    part = data._Part(
        folder,
        "zips/" + folder + ".zip",
        len(packet),
        hashlib.sha256(packet).hexdigest(),
        len(files),
        sum(map(len, files.values())),
        tree.hexdigest(),
    )
    return part, packet


class Response(io.BytesIO):
    def __init__(self, request, packet):
        start, end = map(int, request.get_header("Range")[6:].split("-"))
        super().__init__(packet[start : end + 1])
        self.url = request.full_url
        self.status = 206
        self.headers = {
            "Content-Length": str(end - start + 1),
            "Content-Range": f"bytes {start}-{end}/{len(packet)}",
        }

    def geturl(self):
        return self.url


class CocoData(unittest.TestCase):
    def setUp(self):
        temp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.root, self.cache = temp / "lab", temp / "cache"
        self.root.mkdir()
        (self.cache / "raw").mkdir(parents=True)
        self.archives = dict(
            [
                fixture(
                    "annotations",
                    {f"instances_{s}2017.json": b"{}" for s in ("train", "val")},
                ),
                fixture("val2017", {"000000000003.jpg": b"three"}),
                fixture(
                    "train2017",
                    {"000000000002.jpg": b"two", "000000000001.jpg": b"one"},
                ),
            ]
        )
        self.train = next(reversed(self.archives))
        self.enterContext(patch.object(data, "_PARTS", tuple(self.archives)))
        self.enterContext(patch.object(data, "_SEGMENT", 83))
        self.enterContext(patch.object(data, "_log"))
        self.sleep = self.enterContext(patch.object(data.time, "sleep"))
        self.space = self.enterContext(
            patch.object(
                data.shutil, "disk_usage", return_value=SimpleNamespace(free=2**40)
            )
        )
        self.opener = self.enterContext(
            patch.object(data.urllib.request, "build_opener")
        )

    def fill(self):
        for folder, (part, blob) in zip(
            (self.cache, self.root, self.cache / "raw"),
            self.archives.items(),
            strict=True,
        ):
            (folder / part.archive).write_bytes(blob)
        return self.cache / "raw" / self.train.archive

    def prepare(self, *, offline=True):
        return data.prepare(self.root, self.cache, offline=offline)

    def test_existing_tree_only_rehashes_real_files(self):
        self.fill()
        folder = self.prepare()
        self.assertEqual(
            {p.name for p in (folder / "annotations").iterdir()}, data._INSTANCES
        )
        self.assertEqual(len(list((folder / "val2017").iterdir())), 1)
        self.assertEqual(len(list((folder / "train2017").iterdir())), 2)
        for f in self.cache.parent.rglob("*.zip"):
            f.unlink()
        with patch.object(data, "_extract", side_effect=AssertionError):
            self.assertEqual(self.prepare(offline=False), folder)
            self.assertEqual(
                data.prepare(self.root / "another", folder, offline=True), folder
            )
        file = folder / "train2017/000000000001.jpg"
        file.write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "changed data"):
            self.prepare()
        self.assertEqual(file.read_bytes(), b"bad")
        self.opener.assert_not_called()

    def test_offline_missing_input_and_space_preflight(self):
        with self.assertRaisesRegex(FileNotFoundError, "Offline"):
            self.prepare()
        self.fill()
        self.space.return_value.free = 0
        with self.assertRaisesRegex(OSError, "GiB"):
            self.prepare(offline=False)
        self.opener.assert_not_called()
        self.assertFalse((self.root / "coco2017").exists())

    def test_bad_archive_is_preserved_and_valid_parts_reused(self):
        path = self.fill()
        original = path.read_bytes()
        path.write_bytes(b"!" + original[1:])
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.prepare(offline=False)
        self.opener.assert_not_called()
        self.assertEqual(path.read_bytes(), b"!" + original[1:])
        self.assertFalse((self.root / "coco2017/train2017").exists())
        path.write_bytes(original)
        with patch.object(data, "_extract", wraps=data._extract) as extract:
            self.prepare()
            extract.assert_called_once()

    def test_reject_links_in_archive_and_destination(self):
        path = self.fill()
        target = self.root / "outside"
        target.mkdir()
        path.unlink()
        path.symlink_to(target)
        with self.assertRaisesRegex(ValueError, "symlink"):
            self.prepare()
        path.unlink()
        path.write_bytes(self.archives[self.train])
        (self.root / "coco2017").mkdir()
        (self.root / "coco2017/train2017").symlink_to(target)
        with self.assertRaisesRegex(ValueError, "directory"):
            self.prepare()
        self.assertFalse(list(target.iterdir()))

    def test_forbidden_zip_members_never_published(self):
        for entry in (
            "../escape",
            "/absolute",
            "train2017/../escape",
            "train2017/other.exe",
            "train2017/000000000003.jpg",
        ):
            with self.subTest(entry=entry):
                path = self.root / "bad.zip"
                path.write_bytes(self.archives[self.train])
                with ZipFile(path, "a") as z:
                    member = ZipInfo(entry)
                    if entry.endswith(".jpg"):
                        member.external_attr = (stat.S_IFLNK | 0o777) << 16
                    z.writestr(member, b"target")
                part = replace(
                    self.train,
                    size=path.stat().st_size,
                    sha=hashlib.sha256(path.read_bytes()).hexdigest(),
                )
                with self.assertRaises(ValueError):
                    data._extract(path, self.root / "train2017", part)
                self.assertEqual(list(self.root.iterdir()), [path])

    def test_missing_archive_retries_only_the_failed_range(self):
        self.fill().unlink()
        calls = []

        def fetch(req, timeout):
            self.assertEqual(req.full_url, data._ORIGIN + self.train.remote)
            self.assertEqual(timeout, 90)
            calls.append(req.get_header("Range"))
            if len(calls) == 2:
                raise TimeoutError
            return Response(req, self.archives[self.train])

        self.opener.return_value.open.side_effect = fetch
        self.prepare(offline=False)
        self.assertEqual(calls[:3], ["bytes=0-82", "bytes=83-165", "bytes=83-165"])
        self.sleep.assert_called_once()
        self.assertEqual(
            (self.root / self.train.archive).read_bytes(), self.archives[self.train]
        )

    def test_existing_user_file_wins_race_with_download(self):
        destination = self.root / self.train.archive

        def fetch(req, timeout):
            if not destination.exists():
                destination.write_bytes(b"another download")
            return Response(req, self.archives[self.train])

        self.opener.return_value.open.side_effect = fetch
        with self.assertRaises(FileExistsError):
            data._download(destination, self.train)
        self.assertEqual(destination.read_bytes(), b"another download")

    def test_duplicate_entry_rejected_before_extraction(self):
        raw = io.BytesIO(self.archives[self.train])
        with ZipFile(raw, "a") as z, self.assertWarns(UserWarning):
            z.writestr("train2017/000000000001.jpg", b"one")
        with ZipFile(raw) as z, self.assertRaisesRegex(ValueError, "duplicate"):
            data._members(z, self.train)

    def test_wrong_range_redirect_and_corrupt_download_are_not_cached(self):
        part = self.train
        dest = self.root / part.archive
        for mode in ("range", "redirect", "corrupt"):
            with self.subTest(mode=mode):

                def fetch(req, timeout, mode=mode):
                    item = Response(req, b"x" * part.size)
                    if mode == "range":
                        item.headers["Content-Range"] = "bytes 0-0/1"
                    if mode == "redirect":
                        item.url = "http://other.example/file"
                    return item

                self.opener.return_value.open.side_effect = fetch
                with self.assertRaises(ValueError):
                    data._download(dest, part)
                self.assertFalse(list(self.root.iterdir()))
