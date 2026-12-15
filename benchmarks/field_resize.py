"""Single-pass COCO resizing ablation for a fixed VV Field checkpoint.

Stretch and letterbox keep the 640-pixel core and the normal 64-pixel border.
Compact removes the empty border for full photos that fit inside one core.
Letterbox pads on the right and bottom via decode.blocks, keeping the mask
of real pixels. Stretch fills the core. Map proposals to source pixels before
applying the original NMS, box votes, class mapping and 100-detection limit.
"""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from volokitin_vision import load_model
from volokitin_vision.detectors.field import decode
from volokitin_vision.detectors.field.net import digest
from volokitin_vision.export import write_json

from .field32_bootstrap import VAL_SHA, predictions, require
from .field32_coco import score
from .field51 import coco_rows, read_cache
from .field51_cache import LIMIT, SEED, select

CORE = 640
MODES = ("stretch", "letterbox", "compact")


def dimensions(size, mode):
    w, h = size
    require(min(w, h) > 0 and mode in MODES, "Invalid image size or resize mode")
    if mode == "stretch":
        return CORE, CORE
    return max(1, round(w * CORE / max(size))), max(1, round(h * CORE / max(size)))


def propose(adapter, image, mode):
    """Exactly one detector pass. Restore with actual rounded dimensions."""
    resized = dimensions(image.size, mode)
    options = {"limit": LIMIT}
    if mode == "compact":
        options["halo"] = 0
    if image.size == resized:
        return decode.proposals(adapter.net, image, **options)
    scaled = image.resize(resized, Image.Resampling.BILINEAR)
    rows = decode.proposals(adapter.net, scaled, **options)
    factor = np.array(image.size, dtype=np.float64) / resized
    rows[:, :4] = np.clip(rows[:, :4] * np.tile(factor, 2), 0, image.size * 2)
    return rows[(rows[:, 2:4] > rows[:, :2]).all(axis=1)]


def decode_frame(rows, size, recipe, key, categories):
    result = decode.combine([rows], size, recipe)
    return coco_rows(key, result[result[:, 5] > 0], categories)


def native_cache(root, path, adapter):
    manifest, cache, _ = read_cache(root, path, "val2017")
    require(
        "resize" not in manifest
        and manifest["checkpoint_sha256"] == adapter.weights_sha256
        and manifest["device"] == adapter.device
        and manifest["recipe"] == adapter.recipe,
        "Expected native cache from the same model, device and recipe",
    )
    return manifest["images"], cache


def collect(args):
    adapter = load_model(
        "field", checkpoint=args.checkpoint, device=args.device
    ).adapter
    require(
        adapter.recipe["views"] == [[1.0, 0]]
        and adapter.recipe["quality"] == 1
        and not adapter.person,
        "Expected COCO-80 Field with one native view",
    )
    labels = args.root / "annotations/instances_val2017.json"
    require(digest(labels) == VAL_SHA, "Expected original COCO val2017 labels")
    data = json.loads(labels.read_bytes())
    cats = sorted([c["id"], c["name"]] for c in data["categories"])
    require(
        cats == [[c.category_id, c.name] for c in adapter.categories],
        "Mismatched COCO categories",
    )
    frames = select(data, "val2017", 5000)
    del data
    if args.native_cache:
        require(args.mode == "letterbox", "Only letterbox reuses native views")
        records, raw = native_cache(args.root, args.native_cache, adapter)
    folder = args.output / "cache" / "val2017"
    folder.mkdir(parents=True, exist_ok=False)
    path = folder / "proposals.npy"
    cache = np.lib.format.open_memmap(path, "w+", np.float32, (len(frames), LIMIT, 7))
    start = time.monotonic()
    images, reused = [], 0
    for i, frame in enumerate(frames):
        key, size = frame["id"], (frame["width"], frame["height"])
        if args.native_cache and size == dimensions(size, args.mode):
            rows = raw[i, : records[i][3]]
            reused += 1
        else:
            with Image.open(args.root / "val2017" / f"{key:012d}.jpg") as im:
                require(im.size == size, f"Unexpected dimensions of frame {key}")
                rows = propose(adapter, im.convert("RGB"), args.mode)
        require(np.isfinite(rows).all(), f"Nonfinite proposals at {key}")
        cache[i, : len(rows)] = rows
        images.append([key, *size, len(rows)])
        if (i + 1) % 250 == 0:
            print(
                args.mode, i + 1, reused, round(time.monotonic() - start, 1), flush=True
            )
    cache.flush()
    del cache
    require(digest(args.checkpoint) == adapter.weights_sha256, "Checkpoint changed")
    manifest = {
        "split": "val2017",
        "seed": SEED,
        "images": images,
        "categories": cats,
        "checkpoint_sha256": adapter.weights_sha256,
        "parameters": sum(p.numel() for p in adapter.net.parameters()),
        "labels_sha256": VAL_SHA,
        "recipe": adapter.recipe,
        "proposals_sha256": digest(path),
        "device": adapter.device,
        "resize": args.mode,
        "core": CORE,
        "reused": reused,
    }
    if args.native_cache:
        manifest["native_manifest_sha256"] = digest(
            args.native_cache / "val2017/manifest.json"
        )
    write_json(folder / "manifest.json", manifest)


def evaluate(args):
    from pycocotools.coco import COCO

    folder = args.output / "cache"
    manifest, cache, data = read_cache(args.root, folder, "val2017")
    require(
        manifest["resize"] in MODES and manifest["core"] == CORE,
        "Unexpected preprocessing",
    )
    stream = args.output / "predictions.jsonl"
    ids = [row[0] for row in manifest["categories"]]
    with stream.open("x") as dest:
        for (key, w, h, count), raw in zip(manifest["images"], cache, strict=True):
            rows = decode_frame(raw[:count], (w, h), manifest["recipe"], key, ids)
            print(json.dumps({"id": key, "rows": rows}, allow_nan=False), file=dest)
    gt = COCO()
    gt.dataset = data
    gt.createIndex()
    checksum = digest(stream)
    rows = predictions(stream, gt, checksum)
    classes = []
    metrics = score(gt, rows, category=None, breakdown=classes)
    report = {
        k: manifest[k]
        for k in (
            "device",
            "recipe",
            "resize",
            "core",
            "reused",
            "checkpoint_sha256",
            "parameters",
            "labels_sha256",
        )
    }
    report.update(
        category="COCO-80",
        maxDets=100,
        frames=len(data["images"]),
        val_manifest_sha256=digest(folder / "val2017/manifest.json"),
        predictions_sha256=checksum,
        metrics=metrics,
        by_category=classes,
    )
    write_json(args.output / "report.json", report)
    print(report["resize"], metrics, flush=True)


def support_rows(rows, labels, category_ids):
    """Best overlap for each label, allowing one proposal to cover multiple labels."""
    from pycocotools import mask

    boxes = np.array(rows[:, :4], np.float64)
    boxes[:, 2:] -= boxes[:, :2]
    same = np.zeros(len(labels))
    best = np.zeros(len(labels))
    if len(boxes) and labels:
        gt = np.array([a["bbox"] for a in labels], np.float64)
        iou = mask.iou(boxes, gt, [0] * len(gt))
        predicted = category_ids[rows[:, 4].astype(int)]
        correct = predicted[:, None] == [a["category_id"] for a in labels]
        same = (iou * correct).max(axis=0)
        best = iou.max(axis=0)
    return zip((a["area"] for a in labels), same, best, strict=True)


def support(args):
    """Coverage diagnostic only. This deliberately does not compute AP or recall."""
    manifest, cache, data = read_cache(args.root, args.cache, "val2017")
    gt = defaultdict(list)
    for label in data["annotations"]:
        if not label["iscrowd"]:
            gt[label["image_id"]].append(label)
    ids = np.array([c[0] for c in manifest["categories"]])
    observations = []
    for (key, w, h, count), raw in zip(manifest["images"], cache, strict=True):
        hits = support_rows(raw[:count], gt[key], ids)
        observations.extend((*row, max(w, h)) for row in hits)
    area, same, best, side = np.array(observations).T
    require(len(area) == 36335 and np.all(best >= same), "Unexpected COCO coverage")
    report = {
        "preprocess": manifest.get("resize", "native"),
        "checkpoint": manifest["checkpoint_sha256"],
        "proposals": manifest["proposals_sha256"],
        "method": (
            "GT-level support before NMS. Non-crowd labels with at least one proposal "
            "reaching IoU, without unique assignment. COCO area uses annotation.area, "
            "S<1024, M<9216. Not AP/AR."
        ),
    }
    for key, group in (
        ("small", area < 1024),
        ("medium", (area >= 1024) & (area < 9216)),
        ("large", area >= 9216),
        ("all", area >= 0),
        ("long_edge_under640", side < CORE),
    ):
        report[key] = {"n": int(group.sum())}
        for cutoff in (0.5, 0.75, 0.9):
            report[key][str(cutoff)] = {
                "same_class": int(np.sum(same[group] >= cutoff)),
                "any_class": int(np.sum(best[group] >= cutoff)),
            }
    write_json(args.output, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    for name, func in (
        ("collect", collect),
        ("evaluate", evaluate),
        ("support", support),
    ):
        sub = commands.add_parser(name)
        sub.set_defaults(func=func)
        sub.add_argument("--root", type=Path, required=True)
        sub.add_argument("--output", type=Path, required=True)
        if func is collect:
            sub.add_argument("--device", choices=("cpu", "mps", "cuda"), default="mps")
            sub.add_argument("--mode", choices=MODES, required=True)
            sub.add_argument("--checkpoint", type=Path, required=True)
            sub.add_argument("--native-cache", type=Path)
        if func is support:
            sub.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.func(args)


if __name__ == "__main__":
    main()
