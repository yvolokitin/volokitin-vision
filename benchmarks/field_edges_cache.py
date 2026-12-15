"""Gather pre-selection VV Field features for assigned cells on COCO train2017 only."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from tools import fieldnext_split as split
from tools.night09 import save, sha
from volokitin_vision import load_model
from volokitin_vision.detectors.field import decode, multi

WIDTHS = (48, 80, 96, 96)
CORE, HALO = 640, 64
SIDE = CORE + 2 * HALO
SEED = 5101
FRAMES = 8192
FORMAT = "vv-field-edges-cache/1"


def selection(data, held, count=FRAMES):
    pool = sorted({im["id"] for im in data["images"]} - set(held) - split.DEMO_IDS)
    return random.Random(SEED).sample(pool, count)


def training_data(root):
    path = root / "annotations/instances_train2017.json"
    if sha(path) != split.TRAIN_SHA256:
        raise ValueError("Unexpected COCO train2017 annotations")
    data = json.loads(path.read_bytes())
    return data, split.holdout_ids(data)


def detector(path, device, categories):
    obj = load_model("field", checkpoint=path, device=device).adapter
    if not isinstance(obj.net, multi.Wide) or [
        (c.category_id, c.name) for c in obj.categories
    ] != sorted((k["id"], k["name"]) for k in categories):
        raise ValueError("Expected COCO Wide model")
    if obj.recipe["views"] != [[1.0, 0]] or obj.recipe["quality"] != 1.0:
        raise ValueError("Expected original single-view parent")
    return obj


def jpeg(train, key, size):
    with Image.open(train / f"{key:012d}.jpg") as raw:
        if raw.size != tuple(size) or max(size) > CORE:
            raise ValueError("Unexpected frame geometry")
        return raw.convert("RGB")


def targets(rows, categories, width, height):
    boxes, ignored = [], []
    for row in rows:
        l, t, w, h = row["bbox"]
        xyxy = (HALO + l, HALO + t, HALO + l + w, HALO + t + h)
        if row.get("iscrowd"):
            ignored.append(xyxy)
        else:
            boxes.append((categories[row["category_id"]], *xyxy))
    return multi.targets(
        np.asarray(boxes, np.float32).reshape(-1, 5),
        ignored,
        SIDE,
        len(categories),
        (HALO, HALO, HALO + width, HALO + height),
        steps=multi.Wide.steps,
        bands=multi.Wide.bands,
        compact=True,
    )


@torch.no_grad()
def gather(net, pixels, y, keys):
    """Each row stores image id, compact target, five geom logits, class logit, geom and neck features."""
    device = next(net.parameters()).device
    frames = torch.from_numpy(pixels).permute(0, 3, 1, 2).to(device)
    features = net.features(frames)
    start = 0
    for p, head in zip(features, net.heads, strict=True):
        cells = p.shape[-1] * p.shape[-2]
        local = y[:, :, start : start + cells]
        start += cells
        batch, cell = np.nonzero(local[:, 6] > 0)
        if not len(cell):
            yield None
            continue
        targets = local[batch, :, cell]
        ids = torch.from_numpy(batch * cells + cell).to(device)
        hidden = head.geom[0](p)
        geom = head.geom[1](hidden)
        cls = head.detect(p)

        def take(t, ids=ids):
            return t.permute(0, 2, 3, 1).reshape(-1, t.shape[1]).index_select(0, ids)

        ci = torch.from_numpy(targets[:, 0].astype(np.int64)).to(device)
        logits = take(cls).gather(1, ci[:, None])
        values = torch.cat((take(geom), logits, take(hidden), take(p)), dim=1)
        prefix = np.array(keys, dtype=np.float32)[batch, None]
        yield np.concatenate((prefix, targets, values.cpu().numpy()), axis=1)
    if start != y.shape[-1]:
        raise ValueError("Targets and features do not share the same grid")


def collect(args):
    data, held = training_data(args.root)
    keys = selection(data, held)
    sizes = {r["id"]: (r["width"], r["height"]) for r in data["images"]}
    annotations = {k: [] for k in keys}
    for r in data["annotations"]:
        if r["image_id"] in annotations:
            annotations[r["image_id"]].append(r)
    obj = detector(args.parent, args.device, data["categories"])
    del data
    categories = {c.category_id: i for i, c in enumerate(obj.categories)}
    path = args.output
    path.mkdir(parents=True, exist_ok=False)
    plan = {
        "format": FORMAT,
        "parent": sha(args.parent),
        "labels": split.TRAIN_SHA256,
        "excluded": split.SELECTION_SHA256,
        "images": keys,
        "seed": SEED,
        "side": SIDE,
        "recipe": obj.recipe,
        "batch": args.batch,
        "device": args.device,
    }
    save(path / "plan.json", plan)
    levels = [[] for _ in WIDTHS]
    begin = time.monotonic()
    for pos in range(0, len(keys), args.batch):
        group = keys[pos : pos + args.batch]
        pixels = np.stack(
            [
                next(decode.blocks(jpeg(args.train, k, sizes[k]), CORE, HALO))[1]
                for k in group
            ]
        )
        y = np.stack([targets(annotations[k], categories, *sizes[k]) for k in group])
        for rows, selected in zip(
            levels, gather(obj.net, pixels, y, group), strict=True
        ):
            if selected is not None:
                rows.append(selected)
        if pos == 0 or (pos + len(group)) % 256 == 0:
            print(
                "images",
                pos + len(group),
                "/",
                len(keys),
                "seconds",
                round(time.monotonic() - begin, 1),
                flush=True,
            )
    records = []
    for step, width, parts in zip(multi.Wide.steps, WIDTHS, levels, strict=True):
        rows = np.concatenate(parts)
        if rows.shape[1] != 15 + 2 * width or not np.isfinite(rows).all():
            raise ValueError("Invalid feature cache")
        out = path / f"stride{step}.npy"
        np.save(out, rows, allow_pickle=False)
        records.append({"step": step, "count": len(rows), "sha256": sha(out)})
    save(path / "manifest.json", dict(**plan, levels=records))
    print("cells", [r["count"] for r in records], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "train", "parent", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--batch", type=int, default=4)
    torch.set_num_threads(2)
    collect(parser.parse_args())
