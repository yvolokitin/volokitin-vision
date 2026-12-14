"""VisDrone partitions, native pixel sampling and deterministic evaluation records."""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from io import BytesIO

import numpy as np
from PIL import Image

from benchmarks import data17, vision17, vismetric17
from benchmarks.search32_net import DEFAULT_CLASSES, SIDE, targets

IDENTITIES = {
    "train": "9fec034a831ee4ae407da61b5d579d382eac872bd24eae804eb7c376b16258c0",
    "val": "98fb2ec414b43ca42233c15785cbf0ea0d0b5ef0703cf57db275a5542cf25a70",
}
# VisDrone train prefixes also seen in the public validation filenames. Exclude all
# of them even during final training. This also allows training with val unavailable.
SHARED = frozenset(
    [
        "0000072",
        "0000076",
        "0000165",
        "0000166",
        "0000196",
        "0000199",
        "0000220",
        "0000223",
        "0000237",
        "0000256",
        "0000263",
        "0000273",
        "0000290",
        "0000293",
        "0000300",
        "0000303",
        "0000308",
        "0000313",
        "0000315",
        "0000323",
        "0000342",
        "0000345",
        "0000348",
        "0000358",
    ]
)
# VisDrone wire box: quantized x1 y1 x2 y2 in sixteenths of a source pixel,
# score as IEEE binary32 and class 1..10. Widths and heights are computed on decode.
WIRE = np.dtype([("xyxy", "<u2", (4,)), ("score", "<f4"), ("label", "u1")])
MAX_BOXES = 500
VAL_CAP = 548 * (2 + MAX_BOXES * WIRE.itemsize)


def original(vis, split):
    frames = data17.read_split(vis, split)
    fingerprint, hashes = vision17.identity(frames)
    if IDENTITIES[split] != fingerprint:
        raise ValueError(f"Incorrect VisDrone {split} identity")
    return frames, hashes


def partitions(frames, hashes):
    """Lock three *disjoint* selection sets by sequence prefix and guard duplicate JPEGs."""
    counts = Counter(f.name.split("_")[0] for f in frames)
    order = sorted(
        counts.keys() - SHARED,
        key=lambda x: hashlib.sha256(f"vv32|{x}".encode()).digest(),
    )
    groups = {}
    totals = [0, 0, 0]
    for prefix in order:
        if counts[prefix] > 72:
            continue
        for i, size in enumerate((80, 192, 384)):
            if totals[i] < size:
                groups[prefix] = i
                totals[i] += counts[prefix]
                break
    panels = [[], [], []]
    fit, final, seen = [], [], {}
    for frame in frames:
        prefix = frame.name.split("_")[0]
        index = groups.get(prefix, -1) if prefix not in SHARED else -2
        if seen.setdefault(hashes[frame.name], index) != index:
            raise ValueError("Duplicate training JPEG across partitions")
        if index != -2:
            final.append(frame)
            (fit if index == -1 else panels[index]).append(frame)
    if [len(fit), len(final), *map(len, panels)] != [5421, 6174, 136, 206, 411] or len(
        seen
    ) != 6469:
        raise ValueError("Unexpected group or duplicate partition")
    return fit, final, panels


def index_frames(root, split):
    """Prepare a pinned manifest once instead of hashing a full ZIP in each worker."""
    from tools.night09 import save, sha

    frames, hashes = original(root / "data", split)
    if split == "train":
        partitions(frames, hashes)
    else:
        stems = {
            p.stem.split("_")[0]
            for p in (root / "data/VisDrone2019-DET-train/images").glob("*.jpg")
        }
        if stems & {f.name.split("_")[0] for f in frames} != SHARED:
            raise ValueError("Unexpected validation prefixes")
    path = root / (split + "-index.json")
    save(path, {f.name: [hashes[f.name], f.rows] for f in frames})
    return sha(path)


def read_index(root, split, checksum):
    """Read the fixed sorted pair manifest and reconstruct the training view."""
    path = root / (split + "-index.json")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != checksum:
        raise ValueError("Dataset index changed")
    records = json.loads(raw)
    if (
        hashlib.sha256(json.dumps(records, separators=(",", ":")).encode()).hexdigest()
        != IDENTITIES[split]
    ):
        raise ValueError("Incorrect training index")
    result, hashes = [], {}
    images = root / "data" / f"VisDrone2019-DET-{split}" / "images"
    for name, (digest, rows) in records.items():
        valid, ignore, zero = [], [], []
        for record in rows:
            x, y, w, h, flag, label = record[:6]
            box = (x, y, x + w, y + h)
            if not w or not h:
                zero.append(record)
            elif flag and 1 <= label <= 10:
                valid.append((label, box))
            else:
                ignore.append(box)
        hashes[name] = digest
        result.append(
            data17.Frame(name, images / (name + ".jpg"), rows, valid, ignore, zero)
        )
    return result, hashes


def _sample(frame, image, rng, spec, draw, *, focus=None, classes=DEFAULT_CLASSES):
    side = SIDE
    # Match the random stream across every configuration, varying only the requested factors.
    u = rng.uniform(-1.0, 1.0)
    factor = 2.0 ** (u * (1.0 if spec["wide_zoom"] else 0.25))
    length = max(1, round(side / factor))
    factor = side / length
    w, h = image.size
    person = [b for label, b in frame.boxes if label in (1, 2)]
    pool = person if draw < 2 and person else [b for _, b in frame.boxes]
    if focus is not None:
        pool = [focus]
    if draw < 4 and pool:
        l, t, r, b = rng.choice(pool)
        x = round((l + r) * 0.5 - rng.uniform(0.15, 0.85) * length)
        y = round((t + b) * 0.5 - rng.uniform(0.15, 0.85) * length)
    else:
        x = rng.randint(min(0, w - length), max(0, w - length))
        y = rng.randint(min(0, h - length), max(0, h - length))
    rgb = image.crop((x, y, x + length, y + length))
    if length != side:
        rgb = rgb.resize((side, side), Image.Resampling.BILINEAR)
    flip = rng.random() < 0.5
    if flip:
        rgb = rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

    def convert(rect):
        l, t, r, b = rect
        left, right = (l - x) * factor, (r - x) * factor
        if flip:
            left, right = side - right, side - left
        return left, (t - y) * factor, right, (b - y) * factor

    labels = [(cat, *convert(box)) for cat, box in frame.boxes]
    voids = [convert(box) for box in frame.ignored]
    a, b, c, d = convert((0, 0, w, h))
    region = (max(12, a), max(12, b), min(side - 12, c), min(side - 12, d))
    target = targets(labels, voids, region, spec, classes=classes)
    return np.asarray(rgb), target


def draws(frames, seed, start, steps):
    """Two images and six crops per image. Keep the stream addressable after a restart."""
    previous = -1
    for step in range(start, steps):
        group = []
        for j in (2 * step, 2 * step + 1):
            epoch, index = divmod(j, len(frames))
            if epoch != previous:
                order = list(frames)
                random.Random(seed + 1_000_003 * epoch).shuffle(order)
                previous = epoch
            group.append((order[index], (seed << 40) + j))
        yield group


def prepare(group, hashes, spec):
    samples = []
    for frame, seed in group:
        raw = frame.path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != hashes[frame.name]:
            raise ValueError(f"VisDrone input changed: {frame.name}")
        rng = random.Random(seed)
        with Image.open(BytesIO(raw)) as handle:
            img = handle.convert("RGB")
            samples.extend(_sample(frame, img, rng, spec, i) for i in range(6))
    return tuple(np.stack(part) for part in zip(*samples))


def pack_boxes(detections, width, height):
    if len(detections) > MAX_BOXES or max(width, height) > 4095:
        raise ValueError("Out-of-range VisDrone result")
    a = np.empty(len(detections), WIRE)
    if len(a):
        xy = np.array([d.xyxy for d in detections], dtype=float)
        if (
            not np.isfinite(xy).all()
            or np.any(xy[:, 2:] <= xy[:, :2])
            or np.any(xy < 0)
            or np.any(xy[:, 2:] > [width, height])
            or any(not 1 <= d.category_id <= 10 for d in detections)
        ):
            raise ValueError("Invalid source geometry")
        q = np.rint(xy * 16)
        collapsed = q[:, 2:] == q[:, :2]
        q[:, :2] = np.where(collapsed, np.floor(xy[:, :2] * 16), q[:, :2])
        q[:, 2:] = np.where(collapsed, q[:, :2] + 1, q[:, 2:])
        a["xyxy"] = q
        a["score"] = [d.score for d in detections]
        a["label"] = [d.category_id for d in detections]
    return len(a).to_bytes(2, "little") + a.tobytes()


def score_wire(frames, raw):
    pred, gt, sizes, cursor = {}, {}, {}, 0
    for f in frames:
        if cursor + 2 > len(raw):
            raise ValueError("Truncated validation header")
        n = int.from_bytes(raw[cursor : cursor + 2], "little")
        cursor += 2
        if n > MAX_BOXES or cursor + n * WIRE.itemsize > len(raw):
            raise ValueError("Invalid detection count")
        a = np.frombuffer(raw, WIRE, count=n, offset=cursor)
        cursor += n * WIRE.itemsize
        with Image.open(f.path) as image:
            sizes[f.name] = image.size
        xy = a["xyxy"].astype(float) / 16.0
        s = a["score"]
        if (
            np.any(xy[:, 2:] <= xy[:, :2])
            or np.any(xy[:, 2:] > sizes[f.name])
            or not np.isfinite(s).all()
            or np.any((s <= 0) | (s > 1))
            or np.any(s[1:] > s[:-1])
            or np.any((a["label"] < 1) | (a["label"] > 10))
        ):
            raise ValueError("Invalid encoded detection")
        values = np.column_stack(
            (xy[:, :2], xy[:, 2:] - xy[:, :2], s, a["label"], np.full((n, 2), -1))
        )
        pred[f.name] = values
        gt[f.name] = f.rows
    if cursor != len(raw):
        raise ValueError("Trailing validation bytes")
    return vismetric17.score(gt, pred, image_sizes=sizes)
