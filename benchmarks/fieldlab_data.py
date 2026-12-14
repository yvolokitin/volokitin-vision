"""Frame-exact continuation split and deterministic sample stream for VV Field Lab."""

from __future__ import annotations

import hashlib
import random
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO

import numpy as np
from PIL import Image

from benchmarks import search32_data as vis
from benchmarks.fit_field32 import heldout
from volokitin_vision.detectors.field import multi
from volokitin_vision.detectors.field.sample import sample

PARENT_SPLIT = "72c6457f77e1634b96e6fad86353195bc9a1fde1f6283b012ab7b35b42e5cf44"
FIT = "90f56c050a0e325878be1692b56753566b5bc7d69c2c88bf91352715421c1869"
PANELS = (
    "09191f5a124dcd091a89bafbb14c61b648617b1f6daa336e32e5f9c74ccc384a",
    "73b4087937fabdce438b21b1a9b26254e03aa11208dfae5e6abd4f654470a4af",
    "1f3c2875aa6498b20957858ea56c0d32a7894f469a178803e34cb54ddaa570b3",
    "816870f1c1e6c630c9f53911bb111e1ef949b1b70cadf300447430038be24bfb",
)


def name_hash(frames):
    return hashlib.sha256("\n".join(f.name for f in frames).encode()).hexdigest()


def prefix(frame):
    return frame.name.split("_")[0]


def partition(frames, hashes):
    parent = [f for f in frames if not heldout(f)]
    fit = [f for f in parent if prefix(f) not in vis.SHARED]
    if (
        len(parent) != 5973
        or name_hash(parent) != PARENT_SPLIT
        or len(fit) != 5687
        or name_hash(fit) != FIT
    ):
        raise ValueError("Unexpected original or continuation split")
    # Keep out all frames used for checkpoint/decoder selection (1..10)
    # or threshold calibration (11..30) within their original prefixes.
    by_group = defaultdict(list)
    for frame in sorted(frames, key=lambda f: hashlib.sha256(f.name.encode()).digest()):
        if heldout(frame) and prefix(frame) not in vis.SHARED:
            by_group[prefix(frame)].append(frame)
    one, two = by_group["9999985"][30:], by_group["9999998"][30:]
    panels = [
        one[a:b] + two[c:d]
        for a, b, c, d in (
            (0, 12, 0, 76),
            (12, 24, 76, 160),
            (24, 36, 160, 244),
            (36, 49, 244, 336),
        )
    ]
    if (
        tuple(map(name_hash, panels)) != PANELS
        or len(one) + len(two) != 385
        or set(map(prefix, parent)) & set(map(prefix, one + two))
    ):
        raise ValueError("Unexpected selection groups")
    untouched = {hashes[f.name] for f in one + two}
    selected = {g.name for g in one + two}
    used = {hashes[f.name] for f in frames if f.name not in selected}
    if len(untouched) != 385 or untouched & used:
        raise ValueError("Duplicate images in the selection sets")
    return fit, panels


def score_unshared(frames, raw):
    """Keep only validation prefixes absent from the entire original training corpus."""
    filtered = []
    subset = bytearray()
    cursor = 0
    for frame in frames:
        n = int.from_bytes(raw[cursor : cursor + 2], "little")
        end = cursor + 2 + n * vis.WIRE.itemsize
        if n > vis.MAX_BOXES or end > len(raw):
            raise ValueError("Invalid VisDrone frame")
        if prefix(frame) not in vis.SHARED:
            filtered.append(frame)
            subset.extend(raw[cursor:end])
        cursor = end
    if (
        cursor != len(raw)
        or len(filtered) != 520
        or len({prefix(f) for f in filtered}) != 52
    ):
        raise ValueError("Unexpected validation subset")
    return vis.score_wire(filtered, bytes(subset))


def image(frame, hashes):
    if frame.path.is_symlink():
        raise ValueError("Refusing replaced image")
    raw = frame.path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != hashes[frame.name]:
        raise ValueError("Image changed: " + frame.name)
    with Image.open(BytesIO(raw)) as im:
        return im.convert("RGB")


def pools(frames):
    """Build sampling indices from the continuation training fold alone."""
    by_class, small = defaultdict(list), []
    for frame in frames:
        for index, (category, box) in enumerate(frame.boxes):
            left, top, right, bottom = box
            a, b = sorted((right - left, bottom - top))
            if a < 2 or b > 16 * a:
                continue
            by_class[category].append((frame, index))
            if a * b < 32**2:
                small.append((frame, index))
    if not small or not by_class:
        raise ValueError("No focus crops")
    return [by_class[k] for k in sorted(by_class)], small


def batch(frames, hashes, indices, spec, seed, index):
    rng = random.Random((seed << 40) + index)
    side = spec["side"]
    crops = 3 if side == 384 else 2
    if (
        side < 192
    ):  # preflight uses the same sampling and objective at lower memory cost
        crops = 1
    sampling = spec["sampling"]
    zoom = {
        "standard": (-0.72, 1.18),
        "balanced": (-0.72, 1.18),
        "tiny": (-0.55, 1.45),
    }[sampling]
    samples = []
    for slot in range(4):
        focus = None
        if slot < 2 and sampling != "standard":
            pool = indices[1] if sampling == "tiny" else rng.choice(indices[0])
            frame, focus = rng.choice(pool)
        else:
            frame = rng.choice(frames)
        with image(frame, hashes) as rgb:
            for j in range(crops):
                # Half of the source frames favor underrepresented labels or tiny targets.
                box = frame.boxes[focus][1] if j == 0 and focus is not None else None
                samples.append(
                    sample(
                        frame,
                        side,
                        rng,
                        encoder=multi.targets,
                        image=rgb,
                        zoom_range=zoom,
                        focus=box,
                        priority=focus,
                    )
                )
    return tuple(np.stack(arr) for arr in zip(*samples))


def batches(frames, hashes, job, start, workers=2):
    """At most four prepared batches per GPU, deterministic after a restart."""
    indices = pools(frames)
    args = frames, hashes, indices, job["config"], job["seed"]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        q = deque()
        for i in range(start, job["steps"]):
            q.append(pool.submit(batch, *args, i))
            if len(q) == workers + 2:
                yield q.popleft().result()
        while q:
            yield q.popleft().result()
