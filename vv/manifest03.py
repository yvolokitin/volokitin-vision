"""Portable subset of Songdo train. Require the exact split, weights and local JPEG index."""
import argparse
import json
from pathlib import Path

from . import pilot
from .capture03 import IMAGES, digest
from .prepare import load_songdo


def read(path):
    return json.loads(path.read_bytes())


def save(path, obj):
    with path.open("x", encoding="utf-8") as file:
        json.dump(obj, file, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def validate(inputs, manifest):
    index = inputs / "index1000.json"
    baseline = inputs / "baseline02/baseline.json"
    split = inputs / "split/split.json"
    info = read(split)
    meta = read(baseline)
    names = {r["file"] for r in read(index)}
    history = set(i for m in meta["selectors"].values() for i in m["ids"])
    history.update(i for m in meta["datasets"].values() for i in m["frame_ids"])
    if not (digest(index) == info["index_sha256"] == manifest["index_sha256"]
            and digest(baseline) == info["baseline_sha256"]
            and digest(split) == manifest["split_sha256"] and manifest["coco_sha256"] == pilot.COCO_SHA):
        raise ValueError("Mismatched dataset or baseline")
    frames = manifest["frames"]
    if len(frames) != len(names) or {r["file_name"] for r in frames} != names:
        raise ValueError("Incomplete manifest")
    groups = {s: set() for s in ("validation", "evaluation")}
    selected = set(info["validation"] + info["evaluation"])
    if history & selected or len(selected) != len(info["validation"]) + len(info["evaluation"]):
        raise ValueError("Historical, validation or evaluation IDs intersect")
    for row in frames:
        i = row["id"]
        role = next((s for s in groups if i in info[s]), "excluded")
        if (row["file_name"] != f"{i:05}.jpg" or row["split"] != role
                or row["group"] != info["groups"][str(i)] or sorted([row["width"],row["height"]]) != [2160,3840]):
            raise ValueError(f"Incorrect source {i}")
        if role in groups:
            groups[role].add(row["group"])
    if not all(groups.values()) or set.intersection(*groups.values()):
        raise ValueError("Validation/evaluation groups missing or overlapping")
    return frames


def build(inputs):
    index = inputs / "index1000.json"
    split = inputs / "split/split.json"
    info = read(split)
    train = IMAGES.parent
    data = pilot._subset(pilot._read_coco(train / pilot.COCO), read(index))
    frames, _ = load_songdo(train, None, payload=data)
    for row in frames:
        i = row["id"]
        row.update(group=info["groups"][str(i)], split="validation" if i in info["validation"]
                   else "evaluation" if i in info["evaluation"] else "excluded")
    manifest = dict(source="Songdo Vision v2 train · doi:10.5281/zenodo.21728430 · CC BY 4.0",
                    index_sha256=digest(index), split_sha256=digest(split),
                    coco_sha256=pilot.COCO_SHA, frames=frames)
    validate(inputs, manifest)
    save(inputs / "manifest.json", manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    build(parser.parse_args().inputs)
