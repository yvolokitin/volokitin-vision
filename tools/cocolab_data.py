"""COCO-80 station inputs. The cache is read-only. Only HTTPS downloads use the network."""

from __future__ import annotations

import hashlib
import http.client
import os
import re
import shutil
import stat
import sys
import tempfile
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

_ORIGIN = "https://s3.amazonaws.com/images.cocodataset.org/"
_BLOCK = 2**20
_SEGMENT = 16 * _BLOCK
_INSTANCES = frozenset(("instances_train2017.json", "instances_val2017.json"))


@dataclass(frozen=True)
class _Part:
    folder: str
    remote: str
    size: int
    sha: str
    count: int
    expanded: int
    fingerprint: str

    @property
    def archive(self):
        return self.remote.rsplit("/", 1)[-1]


# Archive digests from VV-Datasets.txt. Expanded digests are computed from the
# verified archives in lexical order of filenames, excluding non-instance labels.
_PARTS = (
    _Part(
        "annotations",
        "annotations/annotations_trainval2017.zip",
        252907541,
        "113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268",
        2,
        489773314,
        "f65ab6330a4efd722a145187c8ad2a1675f7a1fea1f496e73ed7a9fd299e8608",
    ),
    _Part(
        "val2017",
        "zips/val2017.zip",
        815585330,
        "4f7e2ccb2866ec5041993c9cf2a952bbed69647b115d0f74da7ce8f4bef82f05",
        5000,
        814705164,
        "dc125525cc0f9dfc048e81a7da66c2816617cc3d669f598f167c70f33527ca48",
    ),
    _Part(
        "train2017",
        "zips/train2017.zip",
        19336861798,
        "69a8bb58ea5f8f99d24875f21416de2e9ded3178e903f1f7603e283b9e06d929",
        118287,
        19314466396,
        "068ffa3a6f4ba90cb37d8b2b1b288c3348b81126b0fc2c0547031613329bd081",
    ),
)


def _log(*message):
    print("COCO", *message, file=sys.stderr, flush=True)


def _directory(path):
    if path.is_symlink() or (path.exists() and not path.is_dir()):
        raise ValueError(f"Expected a real directory: {path}")
    return path.is_dir()


def _open(path):
    """Refuse symlinks, pipes, devices and other special files before reading."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise ValueError(f"Expected a regular file: {path}")
    return os.fdopen(fd, "rb")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def _segment(opener, part, start):
    end = min(start + _SEGMENT, part.size) - 1
    length = end - start + 1
    url = _ORIGIN + part.remote
    request = urllib.request.Request(
        url, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
    )
    for attempt in range(6):
        try:
            with opener.open(request, timeout=90) as response:
                if (
                    response.geturl() != url
                    or response.status != 206
                    or response.headers.get("Content-Range")
                    != f"bytes {start}-{end}/{part.size}"
                    or response.headers.get("Content-Length") != str(length)
                    or response.headers.get("Content-Encoding", "identity")
                    != "identity"
                ):
                    raise ValueError(f"Unexpected HTTPS response for {part.archive}")
                data = response.read(length + 1)
                if len(data) > length:
                    raise ValueError(f"Oversized response for {part.archive}")
                if len(data) != length:
                    raise EOFError(f"Incomplete response for {part.archive}")
                return data
        except (OSError, EOFError, http.client.HTTPException) as exc:
            if attempt == 5:
                raise
            _log("retry", part.archive, start, str(exc)[:180])
            time.sleep(2**attempt)


def _download(destination, part):
    # No redirects to HTTP or to a different host. The default HTTPS handler
    # verifies certificates and hostnames. Retry only the interrupted range.
    opener = urllib.request.build_opener(_NoRedirect())
    _log("GET", part.archive, part.size, "bytes")
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        path = Path(tmp) / part.archive
        digest = hashlib.sha256()
        with path.open("xb") as out:
            for start in range(0, part.size, _SEGMENT):
                data = _segment(opener, part, start)
                digest.update(data)
                out.write(data)
                if start % (32 * _SEGMENT) == 0:
                    _log(part.archive, out.tell(), "/", part.size)
        if path.stat().st_size != part.size or digest.hexdigest() != part.sha:
            raise ValueError(f"Invalid download SHA-256: {part.archive}")
        # Link exclusively. A concurrently created user file always wins.
        destination.hardlink_to(path)


def _selected(part, name):
    if part.folder == "annotations":
        if name in _INSTANCES:
            return True
        if re.fullmatch(r"(?:captions|person_keypoints)_(?:train|val)2017\.json", name):
            return False
    elif re.fullmatch(r"[0-9]{12}\.jpg", name):
        return True
    raise ValueError(f"Unexpected member in {part.folder}: {name!r}")


def _members(archive, part):
    seen = set()
    required = {}
    prefix = part.folder + "/"
    for entry in archive.infolist():
        path = entry.filename
        kind = stat.S_IFMT(entry.external_attr >> 16)
        if path in seen or entry.orig_filename != path or not path.startswith(prefix):
            raise ValueError(f"Invalid or duplicate archive path: {path!r}")
        seen.add(path)
        if path == prefix and kind in (0, stat.S_IFDIR) and entry.file_size == 0:
            continue
        if kind not in (0, stat.S_IFREG) or entry.flag_bits & 1:
            raise ValueError(f"Unexpected file type: {path!r}")
        name = path.removeprefix(prefix)
        if _selected(part, name):
            if not 0 < entry.file_size <= part.expanded:
                raise ValueError(f"Unexpected COCO member size: {path!r}")
            required[name] = entry
    if (
        len(required) != part.count
        or sum(x.file_size for x in required.values()) != part.expanded
    ):
        raise ValueError(f"Unexpected COCO file count or size in {part.archive}")
    return required


def _verify(part, rows):
    digest = hashlib.sha256()
    for name in sorted(rows):
        digest.update(name.encode("ascii") + rows[name])
    if len(rows) != part.count or digest.hexdigest() != part.fingerprint:
        raise ValueError(f"Missing or changed data in {part.folder}")
    _log("verified", part.folder, len(rows), "files")


def _verify_existing(folder, part):
    _log("checking", folder)
    rows = {}
    size = 0
    for path in folder.iterdir():
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Unexpected data path: {path}")
        if _selected(part, path.name):
            with _open(path) as source:
                size += os.fstat(source.fileno()).st_size
                if size > part.expanded or len(rows) >= part.count:
                    raise ValueError(f"Oversized COCO data in {folder}")
                rows[path.name] = hashlib.file_digest(source, "sha256").digest()
    _verify(part, rows)


def _extract(path, destination, part):
    _log("checking archive", path)
    with _open(path) as source:
        if (
            os.fstat(source.fileno()).st_size != part.size
            or hashlib.file_digest(source, "sha256").hexdigest() != part.sha
        ):
            raise ValueError(f"Unexpected archive size or SHA-256: {path}")
        source.seek(0)
        with (
            ZipFile(source) as archive,
            tempfile.TemporaryDirectory(dir=destination.parent) as temp,
        ):
            folder = Path(temp) / part.folder
            folder.mkdir()
            rows = {}
            for name, entry in _members(archive, part).items():
                digest = hashlib.sha256()
                with archive.open(entry) as inp, (folder / name).open("xb") as out:
                    while data := inp.read(_BLOCK):
                        digest.update(data)
                        out.write(data)
                rows[name] = digest.digest()
                if len(rows) % 20000 == 0:
                    _log("extracted", part.folder, len(rows), "/", part.count)
            _verify(part, rows)
            if _directory(destination):
                raise FileExistsError(destination)
            folder.rename(destination)


def prepare(root: Path, cache: Path, *, offline: bool) -> Path:
    """Return a verified COCO directory. Never rewrite a user archive or extracted file.

    Allow 21 GiB for extraction, or 40 GiB with all three downloads. Repeated
    calls rehash the actual extracted files and need neither archives nor network.
    """
    base = root / "coco2017"
    _directory(root)
    _directory(cache)
    if not _directory(base):
        for candidate in (
            root,
            cache,
            cache / "extracted",
            cache / "raw",
            cache / "coco2017",
        ):
            if _directory(candidate) and all(
                _directory(candidate / p.folder) for p in _PARTS
            ):
                for part in _PARTS:
                    _verify_existing(candidate / part.folder, part)
                return candidate

    missing = []
    needed = 0
    for part in _PARTS:
        if _directory(base / part.folder):
            _verify_existing(base / part.folder, part)
            continue
        path = None
        for parent in (root, cache, cache / "raw", root / "raw"):
            if _directory(parent):
                candidate = parent / part.archive
                if candidate.is_symlink():
                    raise ValueError(f"Refusing an archive symlink: {candidate}")
                if candidate.exists():
                    path = candidate
                    break
        if path is None:
            if offline:
                raise FileNotFoundError(
                    f"Offline: missing {part.archive} in {cache}, {cache / 'raw'} or {root}"
                )
            needed += part.size
        needed += part.expanded + part.count * 4096
        missing.append((part, path))
    if missing:
        root.mkdir(parents=True, exist_ok=True)
        needed += 2**30
        if shutil.disk_usage(root).free < needed:
            raise OSError(
                f"COCO needs at least {needed / 2**30:.2f} GiB free under {root}"
            )
        base.mkdir(exist_ok=True)
        for part, path in missing:
            if path is None:
                path = root / part.archive
                _download(path, part)
            _extract(path, base / part.folder, part)
    return base
