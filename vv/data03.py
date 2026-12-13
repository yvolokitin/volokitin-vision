"""Verify or recover indexed Songdo Vision v2 train JPEGs for Pilot 03.

No annotations or model downloads. Network access requires --fetch. Existing
archives and partial downloads are read-only. Source and licence in DATASETS.md.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from http.client import HTTPException
from io import BytesIO
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from time import sleep
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import zlib

from . import pilot
from .download import ARCHIVE_BYTES, BASE
from .paths import DATA


URL = f"{BASE}/train.zip?download=1"
CHUNK = 4 * 1024**2
ATTEMPTS = 6


def _index(path):
    rows = json.loads(Path(path).read_bytes())
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a non-empty list of indexed JPEGs")
    names = set()
    for r in rows:
        if (not isinstance(r, dict)
                or not re.fullmatch(r"[0-9]{5}\.jpg", str(r.get("file")))
                or r["file"] in names
                or any(type(r.get(key)) is not int for key in ("offset", "size", "length", "crc"))
                or not (0 < r["length"] < 12_000_000 and 0 < r["size"] < 12_000_000)
                or not 0 <= r["offset"] <= ARCHIVE_BYTES["train"] - r["length"]
                or not 0 <= r["crc"] < 2**32
                or any(not isinstance(r.get(k), str) or not re.fullmatch("[0-9a-f]{64}", r[k])
                       for k in ("sha256", "jpeg_sha256"))):
            raise ValueError("Invalid train index entry or duplicate JPEG")
        names.add(r["file"])
    rows.sort(key=lambda r: r["offset"])
    if any(a["offset"] + a["length"] > b["offset"] for a, b in zip(rows, rows[1:])):
        raise ValueError("Overlapping train index entries")
    return rows


def _groups(rows):
    """Include small local ZIP headers but avoid downloading already verified images."""
    group = []
    for row in rows:
        end = row["offset"] + row["length"]
        if group and (end - group[0]["offset"] > CHUNK
                      or row["offset"] - group[-1]["offset"] - group[-1]["length"] > 4096):
            yield group
            group = []
        group.append(row)
    if group:
        yield group


def _download(rows):
    start = rows[0]["offset"]
    end = rows[-1]["offset"] + rows[-1]["length"]
    span = f"{start}-{end-1}"
    request = Request(URL, headers={"Range": f"bytes={span}", "Accept-Encoding": "identity"})
    for attempt in range(ATTEMPTS):
        delay = min(60, 2**(attempt+1))
        try:
            with urlopen(request, timeout=120) as response:
                # Never consume a full 12.9 GB response if the server ignores Range.
                expected = f"bytes {span}/{ARCHIVE_BYTES['train']}"
                if response.status != 206 or response.headers.get("Content-Range") != expected:
                    raise ValueError(f"Zenodo did not confirm train.zip range {span}")
                block = response.read(end - start + 1)
            if len(block) != end - start:
                raise OSError("Truncated or oversized range response")
            with BytesIO(block) as stream:
                stream.name = f"train.zip bytes {span}"
                return [pilot._decode(stream, dict(r, offset=r["offset"] - start)) for r in rows]
        except (HTTPException, OSError) as exc:
            if isinstance(exc, HTTPError):
                exc.close()
                if exc.code not in (408, 429, 500, 502, 503, 504):
                    raise
                retry = (exc.headers or {}).get("Retry-After", "")
                if retry.isdecimal():
                    delay = max(delay, min(300, int(retry)))
            if attempt + 1 == ATTEMPTS:
                raise
            print(f"Range {span}: {exc}. Retry in {delay}s.", flush=True)
            sleep(delay)


def _save(images, row, jpeg):
    path = images / row["file"]
    if hashlib.sha256(jpeg).hexdigest() != row["jpeg_sha256"]:
        raise ValueError(f"JPEG SHA-256 mismatch for {path.name}")
    # Publish a complete file exclusively. A failed transfer cannot leave a
    # partial JPEG that would conflict with the next invocation.
    tmp = NamedTemporaryFile(dir=images, delete=False)
    staging = Path(tmp.name)
    try:
        with tmp:
            tmp.write(jpeg)
        os.link(staging, path)
    finally:
        staging.unlink(missing_ok=True)


def restore(index, *, data=DATA, fetch=False, workers=1):
    if not 1 <= workers <= 8:
        raise ValueError("Expected 1 to 8 workers")
    rows = _index(index)
    root = Path(data) / "songdo-v2"
    train = root / "train"
    images, marker = train / "images", train / ".vv-songdo-v2"
    archives = (root / "train.zip", root / "train.zip.part")
    pilot._check_path(root, train, images, marker, *archives)
    missing = []
    for row in rows:
        path = images / row["file"]
        pilot._check_path(path)
        if not path.exists():
            missing.append(row)
            continue
        if (not path.is_file() or path.stat().st_size != row["size"]
                or hashlib.sha256(path.read_bytes()).hexdigest() != row["jpeg_sha256"]):
            raise ValueError(f"Existing JPEG differs, leaving untouched: {path}")
    print(f"Verified {len(rows)-len(missing)}/{len(rows)} existing JPEGs", flush=True)
    if not missing:
        return images

    size, archive = max(((p.stat().st_size, p) for p in archives if p.is_file()),
                        key=lambda pair: pair[0], default=(0, None))
    local = [r for r in missing if r["offset"] + r["length"] <= size]
    remote = missing[len(local):]
    if remote and not fetch:
        raise ValueError(f"Need {len(remote)} more JPEGs. Supply train.zip or .part, or pass --fetch")
    if not train.exists():
        train.mkdir(parents=True)
        marker.touch(exist_ok=False)
    images.mkdir(exist_ok=True)
    if local:
        with archive.open("rb") as stream:
            for row in local:
                _save(images, row, pilot._decode(stream, row))
        print(f"Restored {len(local)} JPEGs from {archive}", flush=True)
    done = len(rows) - len(remote)
    def receive(group):
        for row, jpeg in zip(group, _download(group), strict=True):
            _save(images, row, jpeg)
        return len(group)

    groups = list(_groups(remote))
    # Bound concurrent requests and outstanding jobs so an interruption is easy to resume.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i in range(0, len(groups), workers*2 if workers > 1 else 1):
            batch = groups[i:i+(workers*2 if workers > 1 else 1)]
            for count in pool.map(receive, batch):
                done += count
                print(f"Verified {done}/{len(rows)} JPEGs", flush=True)
    return images


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True, help="Pilot 03 train JPEG index with SHA-256")
    parser.add_argument("--fetch", action="store_true", help="Fetch missing train.zip ranges from Zenodo")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent train ranges (1 to 8)")
    args = parser.parse_args()
    try:
        print(restore(args.index, fetch=args.fetch, workers=args.workers))
    except (OSError, ValueError, HTTPException, zlib.error) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
