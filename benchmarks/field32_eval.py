"""Decode VV Field in source coordinates. Held-out train groups, official DET or native diagnostics."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from volokitin_vision.detectors.field.decode import proposals, suppress
from volokitin_vision.detectors.field.net import digest, restore

from . import data17, vismetric17
from .fit_field32 import heldout


def select(root, split, limit):
    if split == "val":
        items = data17.read_split(root, "val")
    elif split in ("internal", "balanced"):
        items = tuple(
            sorted(
                (f for f in data17.read_split(root, "train") if heldout(f)),
                key=lambda f: hashlib.sha256(f.name.encode()).digest(),
            )
        )
        if split == "balanced":
            by_group = {}
            for f in items:
                by_group.setdefault(f.name.split("_")[0], []).append(f)
            items = tuple(
                group[i]
                for i in range(10)
                for group in by_group.values()
                if len(group) > i
            )
    else:
        raise ValueError(split)
    return items[:limit]


def run(args):
    folder = args.output
    folder.mkdir(parents=True, exist_ok=False)
    model, step = restore(args.checkpoint, args.device)
    model.to(memory_format=torch.channels_last)
    if model.names != tuple(vismetric17.CLASSES):
        raise ValueError("Expected ten VisDrone classes")
    frames = select(args.root, args.split, args.limit)
    scores = {}
    sizes = {}
    timings = []
    options = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    report = {
        "options": options,
        "checkpoint_sha256": digest(args.checkpoint),
        "step": step,
        "frames": len(frames),
    }
    if args.raw:
        report["raw_sha256"] = {}
    with (folder / "predictions.jsonl").open("x") as out:
        for i, f in enumerate(frames):
            with Image.open(f.path) as im:
                image = im.convert("RGB")
            sizes[f.name] = image.size
            t0 = time.monotonic()
            c = np.concatenate(
                [
                    proposals(model, image, v, flip=flip, core=args.core)
                    for v in args.scales
                    for flip in range(1 + args.flip)
                ]
            )
            d = suppress(c, iou=args.iou, quality=args.quality)
            timings.append(time.monotonic() - t0)
            if args.raw:
                file = folder / (f.name + ".npy")
                np.save(file, c)
                report["raw_sha256"][f.name] = digest(file)
            rows = [
                [l, t, r - l, b - t, score, int(cls) + 1, -1, -1]
                for l, t, r, b, cls, score in d.tolist()
            ]
            scores[f.name] = rows
            print(
                json.dumps(
                    {
                        "name": f.name,
                        "size": image.size,
                        "rows": rows,
                        "seconds": timings[-1],
                    },
                    allow_nan=False,
                ),
                file=out,
            )
            if (i + 1) % 25 == 0:
                print("done", i + 1, len(frames), sum(timings), flush=True)
    stats = vismetric17.score(
        {f.name: f.rows for f in frames}, scores, image_sizes=sizes
    )
    report.update(metrics=stats, mean_seconds=float(np.mean(timings)))
    (folder / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(step, len(frames), {k: v for k, v in stats.items() if k != "per_class"})
    print("pedestrian", stats["per_class"].get(1, stats["per_class"].get("1")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "output", "checkpoint"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument(
        "--split", choices=["internal", "balanced", "val"], default="internal"
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--core", type=int, default=640)
    parser.add_argument("--scales", nargs="+", type=float, default=[1.0])
    parser.add_argument("--quality", type=float, default=1.0)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--raw", action="store_true")
    parser.add_argument("--flip", action="store_true")
    run(parser.parse_args())
