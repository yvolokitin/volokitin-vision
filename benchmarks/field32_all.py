"""COCO-80 transfer dataset for a Field checkpoint. Read train2017 only."""

from __future__ import annotations

import hashlib
import json
import random
import re
import zipfile
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

from . import data17

TRAIN_SHA256 = "69a8bb58ea5f8f99d24875f21416de2e9ded3178e903f1f7603e283b9e06d929"
WARMUP_SHA256 = "4185846cdcd4ff391ea19d1f5e1903db04156f55d19650c70a6f181774018cdd"


def warmup_manifest(archive, output):
    """Recreate the exact early subset from the full verified training archive."""
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != TRAIN_SHA256:
            raise ValueError("Unexpected COCO train2017 archive")
        stream.seek(0)
        with zipfile.ZipFile(stream) as z:
            paths = [
                name
                for name in z.namelist()
                if re.fullmatch(r"train2017/[0-9]{12}\.jpg", name)
            ]
            if len(paths) != 118287 or len(set(paths)) != len(paths):
                raise ValueError("Incomplete COCO train2017 archive")
            hashes = {
                name.split("/")[1]: hashlib.sha256(z.read(name)).hexdigest()
                for name in paths[:50000]
            }
    data = json.dumps(hashes, indent=2).encode()
    if hashlib.sha256(data).hexdigest() != WARMUP_SHA256:
        raise ValueError("Training subset differs from the original warm-up")
    with output.open("xb") as manifest:
        manifest.write(data)


def subset_images(folder, manifest, images):
    """Keep exactly the declared train subset and check every original JPEG."""
    records = json.loads(manifest.read_bytes())
    if not isinstance(records, dict) or not records or len(records) >= len(images):
        raise ValueError("Expected a non-empty proper subset of COCO training images")
    selected = {i: name for i, name in images.items() if name in records}
    if len(selected) != len(records):
        raise ValueError("Unknown training image")
    for i, name in selected.items():
        if name != f"{i:012d}.jpg":
            raise ValueError("Invalid training filename")
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != records[name]:
            raise ValueError(f"Image hash mismatch for {name}")
    return selected


def read(args, excluded):
    data = json.loads(
        (args.root / "annotations" / "instances_train2017.json").read_bytes()
    )
    cats = sorted(data["categories"], key=lambda c: c["id"])
    ids = [k["id"] for k in cats]
    names = [k["name"] for k in cats]
    index = {cid: i + 1 for i, cid in enumerate(ids)}
    if len(index) != 80 or len(set(names)) != 80 or len(data["images"]) != 118287:
        raise ValueError("Expected COCO train2017")
    images = {k["id"]: k["file_name"] for k in data["images"]}
    if args.subset:
        if args.smoke:
            raise ValueError("Cannot combine smoke runs and a training subset")
        images = subset_images(args.coco, args.subset, images)
    images = {i: name for i, name in images.items() if i not in excluded}
    if args.smoke:
        if args.steps > 100:
            raise ValueError("Smoke runs cannot be used for full training")
        local = {f.name for f in args.coco.glob("*.jpg")}
        images = {k: n for k, n in images.items() if n in local}
    if not images:
        raise ValueError("Empty training split")
    positive = defaultdict(list)
    ignored = defaultdict(list)
    for row in data["annotations"]:
        key = row["image_id"]
        if key not in images:
            continue
        x, y, w, h = row["bbox"]
        if w <= 0 or h <= 0:
            continue
        xyxy = (x, y, x + w, y + h)
        if row.get("iscrowd"):
            ignored[key].append(xyxy)
        else:
            positive[key].append((index[row["category_id"]], xyxy))
    frames = []
    for key, name in sorted(images.items()):
        if name != f"{key:012d}.jpg":
            raise ValueError("Wrong COCO image name")
        frames.append(
            data17.Frame(
                name,
                args.coco / name,
                (),
                tuple(positive[key]),
                tuple(ignored[key]),
                (),
            )
        )
    return {"coco80": frames}, tuple(names), ids


def visible_targets(boxes, ignored, valid):
    """Supervise the visible extent. Mask tiny and heavily truncated fragments."""
    lo, hi = valid[:2], valid[2:]
    limits = np.tile(lo, 2), np.tile(hi, 2)
    clipped = boxes.copy()
    clipped[:, 1:] = np.clip(boxes[:, 1:], *limits)
    extent = clipped[:, 3:5] - clipped[:, 1:3]
    area = (boxes[:, 3:5] - boxes[:, 1:3]).prod(axis=1)
    keep = (extent.min(axis=1) >= 2) & (extent.prod(axis=1) >= 0.25 * area)
    mask = np.concatenate((np.clip(ignored, *limits), clipped[~keep, 1:]))
    return clipped[keep], mask[(mask[:, 2:] > mask[:, :2]).all(axis=1)]


def augment(frame, side, rng, encoder, *, policy=None):
    """Preserve aspect ratio. Jitter full frames while retaining contextual views."""
    with Image.open(frame.path) as raw:
        rgb = raw.convert("RGB")
    w, h = rgb.size
    if policy not in (None, "visible", "whole", "finish"):
        raise ValueError("Invalid COCO crop policy")
    zoom = (
        rng.uniform(-0.15, 0)
        if policy == "finish"
        else rng.uniform(-0.45, 0 if policy == "whole" else 0.65)
    )
    scale = side / max(w, h) * 2**zoom
    a, b = max(1, round(w * scale)), max(1, round(h * scale))
    x = rng.randint(min(0, side - a), max(0, side - a))
    y = rng.randint(min(0, side - b), max(0, side - b))
    image = Image.new("RGB", (side, side), (114, 114, 114))
    image.paste(rgb.resize((a, b), Image.Resampling.BILINEAR), (x, y))
    flip = rng.random() < 0.5

    def move(data):
        z = data * np.array([a / w, b / h, a / w, b / h], np.float32) + np.array(
            [x, y, x, y], np.float32
        )
        if flip:
            z[:, [0, 2]] = side - z[:, [2, 0]]
        return z

    valid = move(np.array([[0, 0, w, h]], np.float32))[0].clip(0, side)
    boxes = np.asarray([(k - 1, *xy) for k, xy in frame.boxes], np.float32).reshape(
        -1, 5
    )
    boxes[:, 1:] = move(boxes[:, 1:])
    ignore = move(np.asarray(frame.ignored, np.float32).reshape(-1, 4))
    if policy:
        boxes, ignore = visible_targets(boxes, ignore, valid)
    if flip:
        image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if policy != "finish" and rng.random() < 0.75:
        gain = rng.uniform(0.78, 1.22)
        lut = [
            min(255, max(0, round(i * gain + bias)))
            for bias in [rng.uniform(-19, 19) for _ in range(3)]
            for i in range(256)
        ]
        image = image.point(lut)
    return np.asarray(image), encoder(boxes, ignore, side, 80, valid)


def batches(args, groups, encoder, start):
    """Each batch mixes eight shuffled inputs with two class-balanced draws."""
    frames = groups["coco80"]
    by_category = defaultdict(list)
    for f in frames:
        for cls in sorted({k for k, _ in f.boxes}):
            by_category[cls].append(f)
    if not by_category:
        raise ValueError("No COCO objects")
    choices = list(by_category.values())

    def make(step, subset):
        rng = random.Random(args.seed * 1000000000 + step)
        sample = subset + [rng.choice(rng.choice(choices)) for _ in range(2)]
        if step >= args.steps - getattr(args, "finish", 0):
            return [
                augment(f, args.side, rng, encoder, policy="finish") for f in sample
            ]
        policy = getattr(args, "coco_crops", None)
        if policy is None:
            return [augment(f, args.side, rng, encoder) for f in sample]
        if policy not in ("visible", "paired"):
            raise ValueError("Unexpected COCO crop experiment")
        # Alternate slots so that both streams (8 shuffled, 2 balanced)
        # contribute equally to complete images and augmented crops.
        return [
            augment(
                f,
                args.side,
                rng,
                encoder,
                policy="whole" if policy == "paired" and (i + step) % 2 else "visible",
            )
            for i, f in enumerate(sample)
        ]

    def order():
        # A replay starting halfway through a permutation uses the same
        # remaining examples as an uninterrupted fit.
        epoch, at = divmod(start * 8, len(frames))
        while True:
            items = list(frames)
            random.Random(args.seed * 10000000 + epoch).shuffle(items)
            yield from items[at:]
            epoch += 1
            at = 0

    source = order()
    with ThreadPoolExecutor(args.workers) as pool:
        q = deque()
        for i in range(start, args.steps):
            q.append(pool.submit(make, i, [next(source) for _ in range(8)]))
            if len(q) >= args.workers + 1:
                yield q.popleft().result()
        while q:
            yield q.popleft().result()


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=warmup_manifest.__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    warmup_manifest(args.archive, args.output)
