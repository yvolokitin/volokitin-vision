"""Validate the native image cohorts and score the packed person detections."""
from functools import lru_cache
import hashlib
import math
import struct

from volokitin_vision.datasets.coco import ANNOTATIONS, Dataset, _load_split
from volokitin_vision.detectors import Detection
from volokitin_vision.evaluation import average_precision
from volokitin_vision.tiling import iou

from . import collect
from .pilot05 import counts, cutoff, events

SCALE = 2048
HEADER = struct.Struct("<IH")
SCORE = struct.Struct("<f")
MAGIC = b"VV31\x01"
LIMIT = 500
DOMAINS = ("native8", "uav", "sea")
MAX_BINARY = len(MAGIC) + 81 * (HEADER.size + LIMIT * 16)


# Freeze both annotation bytes and the {image_id: decoded RGB digest} mapping.
COHORTS = {
    "native8": ("952664f45ab3d9dfef503c3afce7cc87888788bd37e6bf41054e5324aaf23a80",
                "d309483844cf2fb3a7243ce33294c8f5abc24f2a3252789652ef80dcdd527e81"),
    "uav": ("01b6187515e0484d62fecf1602a1c968e040106963d507b8cd753b0510e1ce5d",
            "3b2c06f173b7024933e218a614d3dc24ad85bf7c1f99787d471e87733ffa4cd7"),
    "sea": ("9cea89e810601d94a6ab6f98bd8096f72d7db892b326cdfd56c73b24f88eb43b",
            "236f074f9ff8b17a28e52a5568cb3c95fbee53548a9b435b262706612f12c000"),
}


def sha(path):
    """Hash the input bytes, including files addressed via a local cache symlink."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def dataset(root, domain):
    valid = (root / domain / "valid").resolve(strict=True)
    label_hash, pixel_hash = COHORTS[domain]
    if sha(valid / ANNOTATIONS) != label_hash:
        raise ValueError(f"Unexpected {domain} annotations")
    categories, frames = _load_split(valid)
    pixels = {str(f.image_id): f.pixel_sha256 for f in frames}
    if collect._digest(pixels) != pixel_hash:
        raise ValueError(f"Unexpected {domain} pixels")
    return Dataset(valid.parent, categories, (), frames)


def _metrics(frames, predicted, categories):
    truth = {f.image_id: f.boxes for f in frames}
    track = [events(f, predicted[f.image_id]) for f in frames]
    metrics = average_precision(truth, predicted, categories, max_detections=LIMIT)
    metrics.update(fixed=counts(track, .25), matched=counts(track, cutoff(track, .5, floor=0.)))
    return metrics


@lru_cache(maxsize=1)
def cohorts(data):
    return {name: dataset(data, name) for name in DOMAINS}


def _row(det, frame):
    x, y, r, b = det.xyxy
    if (det.category_id != 1 or det.name != "person" or not 0 < det.score <= 1
            or not 0 <= x < r <= frame.width or not 0 <= y < b <= frame.height):
        raise ValueError(f"Bad box for {frame.image_id}")
    points = [round(float(c) * SCALE) for c in det.xyxy]
    # Preserve positive area even for predictions narrower than half a quantum.
    for j in (0, 1):
        if points[j] == points[j+2]:
            points[j] = math.floor(float(det.xyxy[j]) * SCALE)
            points[j+2] = points[j] + 1
    return b"".join(v.to_bytes(3, "little") for v in points) + SCORE.pack(det.score)


def pack(datasets, predictions):
    headers = bytearray(MAGIC)
    rows = bytearray()
    if set(predictions) != set(datasets):
        raise ValueError("Unexpected evaluation domains")
    for domain, data in datasets.items():
        subset = predictions[domain]
        if set(subset) != {f.image_id for f in data.valid}:
            raise ValueError(f"Incomplete frames for {domain}")
        for frame in data.valid:
            dets = subset[frame.image_id]
            if len(dets) > LIMIT:
                raise ValueError("Missing frame cap")
            headers.extend(HEADER.pack(frame.image_id, len(dets)))
            for d in sorted(dets, key=lambda a: (-a.score, a.xyxy)):
                rows.extend(_row(d, frame))
    # Byte shuffle improves deflate compression without reducing precision.
    raw = headers + b"".join(rows[i::16] for i in range(16))
    if len(raw) > MAX_BINARY:
        raise ValueError("Too many frames")
    return bytes(raw)


def unpack(datasets, raw):
    if not raw.startswith(MAGIC) or len(raw) > MAX_BINARY:
        raise ValueError("Bad predictions header")
    cursor = len(MAGIC)
    offset = cursor + sum(len(d.valid) for d in datasets.values()) * HEADER.size
    n, extra = divmod(len(raw)-offset, 16)
    if extra or n < 0:
        raise ValueError("Malformed length")
    rows = bytearray(n*16)
    for i in range(16):
        rows[i::16] = raw[offset+i*n:offset+(i+1)*n]
    head = cursor
    cursor = 0
    result = {}
    for domain, data in datasets.items():
        result[domain] = {}
        for f in data.valid:
            key, count = HEADER.unpack_from(raw, head)
            head += HEADER.size
            if key != f.image_id or count > LIMIT or cursor + count * 16 > len(rows):
                raise ValueError(f"Bad list for {domain} {key}")
            window = (0, 0, f.width, f.height)
            ds = result[domain][key] = []
            for _ in range(count):
                coords = tuple(int.from_bytes(rows[j:j+3], "little") / SCALE
                               for j in range(cursor, cursor+12, 3))
                score, = SCORE.unpack_from(rows, cursor+12)
                d = Detection(1, "person", score, coords, 0, window)
                if _row(d, f) != rows[cursor:cursor+16] or ds and score > ds[-1].score:
                    raise ValueError(f"Invalid record for {key}")
                ds.append(d)
                cursor += 16
    if cursor != len(rows):
        raise ValueError("Trailing prediction data")
    return result


def summarize(datasets, raw):
    predictions = unpack(datasets, raw)
    stats = {}
    for domain, data in datasets.items():
        pred = predictions[domain]
        q = _metrics(data.valid, pred, data.categories)
        support = dict(gt=0, tiny_gt=0, supported=0, tiny_supported=0)
        for f in data.valid:
            ds = pred[f.image_id]
            track = events(f, ds)
            tiny = {aid for aid, _, height in track["gt"] if height < 12}
            for point in ("fixed", "matched"):
                tally = q[point]
                hits = sum(aid in tiny and score > tally["score_exclusive"] for aid, score in track["hits"])
                tally["tiny_tp"] = tally.get("tiny_tp", 0) + hits
            for aid, (_, box) in zip(f.annotation_ids, f.boxes, strict=True):
                found = any(iou(d.xyxy, box) >= .5 for d in ds)
                support["gt"] += 1
                support["supported"] += int(found)
                support["tiny_gt"] += int(aid in tiny)
                support["tiny_supported"] += int(aid in tiny and found)
        q["after_cap"] = support
        stats[domain] = q
    return stats
