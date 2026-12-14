"""Rebuild Pilot 12's track sample from the frozen UAVid boxes and raw semantic masks.

The only inputs are the validation split and the original mask root. No review
flags, model outputs or previous analyses participate in source selection.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

ANNOTATIONS = "01b6187515e0484d62fecf1602a1c968e040106963d507b8cd753b0510e1ce5d"
GROUPS = {"uav-lakeside": 31, "uav-residential": 36}


def _verified(path, digest):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch: {path}")
    return path


def _components(human):
    """Eight-connected components of the sparse Human class, in pixel-edge coordinates."""
    ys, xs = np.nonzero(human)
    remaining = set(zip(xs.tolist(), ys.tolist()))
    labels, components = {}, []
    while remaining:
        todo = [remaining.pop()]
        pixels = []
        while todo:
            x, y = todo.pop()
            pixels.append((x, y))
            labels[x, y] = len(components)
            for u in range(x-1, x+2):
                for v in range(y-1, y+2):
                    if (u, v) in remaining:
                        remaining.remove((u, v))
                        todo.append((u, v))
        xx, yy = zip(*pixels)
        count = len(pixels)
        components.append((min(xx), min(yy), max(xx)+1, max(yy)+1, count,
                           sum(xx)/count+.5, sum(yy)/count+.5))
    return labels, components


def _pairs(frame, items, human):
    width, height = frame["width"], frame["height"]
    labels, components = _components(human)
    overlaps, hits = {}, Counter()
    # A shorter, occluded or otherwise ineligible annotation can still share
    # the same silhouette. Count all intersections before applying any filter.
    for ann in items:
        x, y, w, h = ann["bbox"]
        keys = [labels[u, v] for v in range(math.floor(y), math.ceil(y+h))
                for u in range(math.floor(x), math.ceil(x+w)) if (u, v) in labels]
        if len(keys) != ann["mask_pixels"]:
            raise ValueError(f"Unexpected Human pixel count: {ann['id']}")
        overlaps[ann["id"]] = set(keys)
        hits.update(set(keys))
    for ann in items:
        ids = [k for k in overlaps[ann["id"]] if components[k][4] >= 16]
        if len(ids) != 1 or hits[ids[0]] != 1:
            continue
        attrs = ann["attributes"]
        if attrs["occluded"] or not attrs["Foreground"]:
            continue
        x, y, w, h = ann["bbox"]
        l, t, r, b, _, u, v = components[ids[0]]
        if min(x, y, width-x-w, height-y-h, l, t, width-r, height-b) <= 0:
            continue
        if x <= u < x+w and y <= v < y+h:
            yield dict(group=frame["group_id"], sequence=frame["sequence_id"], track=attrs["track_id"],
                       frame=frame["id"], annotation=ann["id"], file_name=frame["file_name"],
                       sha256=frame["sha256"], x=x, y=y, w=w, h=h, mx=l, my=t, mw=r-l, mh=b-t)


def _eligible(row, width, height):
    h = row["h"]
    x, y = row["x"]+row["w"]/2, row["y"]+h/2
    return h >= 16 and min(x, y, width-x, height-y) >= 12*h


def _tracks(rows):
    best = {}
    for row in rows:
        key = row["sequence"], row["track"]
        if key not in best or (-row["h"], row["annotation"]) < (-best[key]["h"], best[key]["annotation"]):
            best[key] = row
    return sorted(best.values(), key=lambda r: (r["group"], r["sequence"], r["track"]))


def select(dataset: Path, masks: Path):
    """Verify every source and mask, then yield the largest eligible view per track."""
    valid = dataset / "valid"
    raw = json.loads(_verified(valid / "_annotations.coco.json", ANNOTATIONS).read_bytes())
    grouped = defaultdict(list)
    for ann in raw["annotations"]:
        grouped[ann["image_id"]].append(ann)
    candidates = []
    for frame in raw["images"]:
        _verified(valid / frame["file_name"], frame["sha256"])
        width, height = frame["width"], frame["height"]
        with Image.open(_verified(masks / frame["mask"], frame["mask_sha256"])) as image:
            if image.mode != "L" or image.size != (width, height):
                raise ValueError(f"Unexpected mask format: {frame['mask']}")
            human = np.asarray(image) == 6
        for row in _pairs(frame, grouped[frame["id"]], human):
            if _eligible(row, width, height):
                candidates.append(row)
    selected = _tracks(candidates)
    if len(candidates) != 101 or Counter(r["group"] for r in selected) != GROUPS:
        raise ValueError("Source population differs from Pilot 12")
    yield from selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset", "masks", "output"):
        parser.add_argument("--"+key, type=Path, required=True)
    args = parser.parse_args()
    records = list(select(args.dataset, args.masks))
    args.output.mkdir(parents=True, exist_ok=False)
    path = args.output / "sources.csv"
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    print(json.dumps(dict(tracks=len(records), groups=GROUPS, annotations_sha256=ANNOTATIONS,
                          sources_sha256=hashlib.sha256(path.read_bytes()).hexdigest())))


if __name__ == "__main__":
    main()
