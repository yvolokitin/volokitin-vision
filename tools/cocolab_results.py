"""Transfer exact COCO-80 predictions and independently score them on val2017.

VVC80 v1 is little-endian. A six-byte signature and the 32-byte SHA-256
of the original JSONL precede 5000 (uint32 image ID, uint8 count) records.
Each detection stores a uint8 category and five float32 values x1,y1,x2,y2,
score. JSONL must use the exact writer from benchmarks.field32_coco,
including key order, decimal rendering and LF. Reject any lossy conversion.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import struct
import sys
from pathlib import Path

_MAGIC = b"VVC80\x01"
_HEADER = struct.Struct("<6s32s")
_FRAME = struct.Struct("<IB")
_DETECTION = struct.Struct("<B5f")
_FRAMES = 5000
_CAP = 100
_MAX_BYTES = _HEADER.size + _FRAMES * (_FRAME.size + _CAP * _DETECTION.size)
_CATEGORIES = frozenset(range(1, 91)) - {12, 26, 29, 30, 45, 66, 68, 69, 71, 83}


def _validate_frame(image_id, previous, count):
    if type(image_id) is not int or not previous < image_id < 2**32 or count > _CAP:
        raise ValueError(
            "Expected strictly increasing uint32 IDs and at most 100 detections"
        )


def _validate_box(category, left, top, right, bottom, score, previous):
    if (
        type(category) is not int
        or category not in _CATEGORIES
        or not 0 <= left < right <= 640
        or not 0 <= top < bottom <= 640
        or not 0 < score <= previous
    ):
        raise ValueError("Invalid COCO category, box or descending score")


def _frame(data, position, previous):
    """Reconstruct xywh in Python double precision, just like the evaluator."""
    image_id, count = _FRAME.unpack_from(data, position)
    _validate_frame(image_id, previous, count)
    position += _FRAME.size
    rows = []
    last_score = 1.0
    for _ in range(count):
        record = _DETECTION.unpack_from(data, position)
        position += _DETECTION.size
        _validate_box(*record, last_score)
        category, x, y, right, bottom, last_score = record
        rows.append(
            {
                "image_id": image_id,
                "category_id": category,
                "bbox": [x, y, right - x, bottom - y],
                "score": last_score,
            }
        )
    line = json.dumps({"id": image_id, "rows": rows}, allow_nan=False)
    return (line + "\n").encode("ascii"), position, image_id, count


def _append(data, line, previous):
    frame = json.loads(line)
    image_id, rows = frame["id"], frame["rows"]
    _validate_frame(image_id, previous, len(rows))
    start = len(data)
    data.extend(_FRAME.pack(image_id, len(rows)))
    last = 1.0
    for row in rows:
        if row["image_id"] != image_id:
            raise ValueError("Detection belongs to another frame")
        x, y, w, h = row["bbox"]
        record = row["category_id"], x, y, x + w, y + h, row["score"]
        _validate_box(*record, last)
        data.extend(_DETECTION.pack(*record))
        last = row["score"]
    # This also catches duplicate/unknown fields and FP64 values that would round.
    if _frame(data, start, previous)[0] != line:
        raise ValueError("Expected lossless float32 xyxy and exact field32_coco JSONL")
    return image_id, len(rows)


def _info(data, digest, size, detections):
    return {
        "frames": _FRAMES,
        "detections": detections,
        "predictions_bytes": size,
        "predictions_sha256": digest.hex(),
        "packed_bytes": len(data),
        "packed_sha256": hashlib.sha256(data).hexdigest(),
    }


def pack_predictions(src: Path, dst: Path) -> dict:
    """Create a new binary file only after validating every reconstructed byte."""
    data = bytearray(_HEADER.size)
    checksum = hashlib.sha256()
    previous = -1
    size = total = 0
    with src.open("rb") as stream:
        for i in range(_FRAMES):
            line = stream.readline(32768)
            if not line.endswith(b"\n"):
                raise ValueError(f"Missing, oversized or incomplete frame {i + 1}")
            try:
                previous, count = _append(data, line, previous)
            except (
                TypeError,
                KeyError,
                ValueError,
                OverflowError,
                struct.error,
            ) as exc:
                raise ValueError(f"Invalid frame {i + 1}: {exc}") from exc
            checksum.update(line)
            size += len(line)
            total += count
        if stream.read(1):
            raise ValueError("Expected exactly 5000 frames")
    digest = checksum.digest()
    _HEADER.pack_into(data, 0, _MAGIC, digest)
    with dst.open("xb") as stream:
        stream.write(data)
    return _info(data, digest, size, total)


def _restore(src):
    with src.open("rb") as stream:
        data = stream.read(_MAX_BYTES + 1)
    if not _HEADER.size <= len(data) <= _MAX_BYTES:
        raise ValueError("Invalid binary prediction size")
    magic, digest = _HEADER.unpack_from(data)
    if magic != _MAGIC:
        raise ValueError("Unknown binary prediction format")
    position = _HEADER.size
    previous = -1
    total = 0
    result = io.BytesIO()
    try:
        for _ in range(_FRAMES):
            line, position, previous, count = _frame(data, position, previous)
            result.write(line)
            total += count
    except struct.error as exc:
        raise ValueError("Truncated binary predictions") from exc
    if position != len(data) or hashlib.sha256(result.getbuffer()).digest() != digest:
        raise ValueError("Unexpected trailing data or predictions SHA-256 mismatch")
    result.seek(0)
    return result, _info(data, digest, len(result.getbuffer()), total)


def restore_predictions(src: Path, dst: Path) -> dict:
    """Write the original JSONL only after checking its embedded digest."""
    result, info = _restore(src)
    with dst.open("xb") as stream:
        stream.write(result.getbuffer())
    return info


def _checked_rows(stream, labels):
    if (
        len(labels.imgs) != _FRAMES
        or set(labels.cats) != _CATEGORIES
        or labels.cats[1]["name"] != "person"
    ):
        raise ValueError("Expected 5000 COCO val2017 images and 80 category IDs")
    detections = []
    for image_id, line in zip(sorted(labels.imgs), stream, strict=True):
        frame = json.loads(line)
        if frame["id"] != image_id:
            raise ValueError("COCO image IDs differ from the predictions")
        image = labels.imgs[image_id]
        for row in frame["rows"]:
            x, y, w, h = row["bbox"]
            if x + w > image["width"] or y + h > image["height"]:
                raise ValueError(f"Prediction outside COCO image {image_id}")
        detections.extend(frame["rows"])
    return detections


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("predictions", "root", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        parser.error("Output must be a new directory")
    stream, report = _restore(args.predictions)

    from pycocotools.coco import COCO

    from benchmarks.field32_coco import score

    path = args.root / "annotations" / "instances_val2017.json"
    with contextlib.redirect_stdout(sys.stderr):
        labels = COCO(str(path))
        rows = _checked_rows(stream, labels)
        metrics = score(labels, rows, category=None)
    report.update(
        category="COCO-80",
        maxDets=_CAP,
        labels_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        metrics=metrics,
    )
    text = json.dumps(report, indent=2, allow_nan=False)
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "predictions.jsonl").open("xb") as out:
        out.write(stream.getbuffer())
    with (args.output / "report.json").open("x", encoding="utf-8") as out:
        print(text, file=out)
    print(text)


if __name__ == "__main__":
    main()
