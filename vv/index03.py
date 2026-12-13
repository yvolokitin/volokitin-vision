"""Rebuild the frozen 1,000-JPEG train index from local ZIP bytes only."""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
import zlib

from .holdout import HEADER, PREFIX_BYTES
from .pilot import _decode

INDEX_SHA256 = "10dc458d01c816663cd58828185c75c1a8227573d10002ff4c18bdc344c4c700"


def blocks(files, tail_after_619):
    for i, path in enumerate(files):
        with path.open("rb") as stream:
            limit = PREFIX_BYTES if i == 0 and tail_after_619 else path.stat().st_size
            while limit:
                chunk = stream.read(min(limit, 1024 * 1024))
                if not chunk:
                    raise ValueError(f"Truncated input {path.name}")
                yield chunk
                limit -= len(chunk)


def build(files, tail_after_619=False):
    """Read the ZIP local headers in sequence, including across chunk boundaries."""
    source = blocks(files, tail_after_619)
    pending = bytearray()

    def take(size):
        while len(pending) < size:
            chunk = next(source, None)
            if not chunk:
                raise ValueError("Incomplete train.zip prefix. Need 2,975,481,009 bytes")
            pending.extend(chunk)
        part = bytes(pending[:size])
        del pending[:size]
        return part

    rows, offset = [], 0
    while len(rows) < 1000:
        magic, _, flags, method, _, _, crc, length, size, n, extra = HEADER.unpack(take(HEADER.size))
        if magic != 0x04034B50 or flags:
            raise ValueError("Unexpected ZIP local header")
        path = take(n).decode("ascii")
        take(extra)
        offset += HEADER.size + n + extra
        if path in ("train/", "train/images/") and length == size == 0:
            continue
        if (method != 8 or not re.fullmatch(r"train/images/[0-9]{5}\.jpg", path)
                or not (0 < length < 12_000_000 and 0 < size < 12_000_000)):
            raise ValueError("Expected deflated Songdo train JPEG")
        raw = take(length)
        row = dict(file=Path(path).name, offset=offset, length=length, size=size, crc=crc,
                   sha256=hashlib.sha256(raw).hexdigest())
        decoded = _decode(BytesIO(raw), dict(row, offset=0))
        row["jpeg_sha256"] = hashlib.sha256(decoded).hexdigest()
        rows.append(row)
        offset += length
    payload = json.dumps(rows, indent=1).encode()
    if hashlib.sha256(payload).hexdigest() != INDEX_SHA256:
        raise ValueError("Unexpected train archive or JPEG order")
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("files", type=Path, nargs="+", help="train.zip or ordered contiguous parts")
    parser.add_argument("--tail-after-619", action="store_true",
                        help="Read exactly the first 619 JPEGs from file 1 and continue in file 2")
    args = parser.parse_args()
    try:
        index = build(args.files, args.tail_after_619)
        with args.out.open("xb") as target:
            target.write(index)
        print(INDEX_SHA256, args.out)
    except (OSError, ValueError, zlib.error) as exc:
        parser.exit(1, f"{exc}\n")
