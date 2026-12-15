"""One-view VV Field features for a trainable multiscale query decoder."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from tools.fieldnext_split import DEMO_IDS, TRAIN_SHA256, holdout_ids
from tools.night09 import encode, sha
from volokitin_vision import load_model
from volokitin_vision.detectors.field import decode, multi
from volokitin_vision.export import write_json

from .field32_bootstrap import require
from .field51 import KEPT, prepare
from .field51_head import WIDTH
from .field_dev import VOCAB, partition
from .field_resize import CORE

CHANNELS = (48, 80, 96, 96)
POINTS = 5
SIZE = POINTS * sum(CHANNELS)
SEED = 6150
TRAIN_COUNT = 16384
FORMAT = "vv-field-decoder-features/1"


def selection(data, part):
    if part in ("reserve", "dev"):
        return partition(data)[part]
    if part != "train":
        raise ValueError("Unexpected split")
    blocked = set(holdout_ids(data)) | DEMO_IDS
    eligible = sorted(i["id"] for i in data["images"] if i["id"] not in blocked)
    return random.Random(SEED).sample(eligible, TRAIN_COUNT)


def records(root, part, *, annotations=False):
    file = root / "annotations/instances_train2017.json"
    require(sha(file) == TRAIN_SHA256, "Expected original COCO train2017 annotations")

    def compact(row):
        if "image_id" in row:
            if not annotations:
                return None
            row.pop("segmentation", None)
        return row

    with file.open() as stream:
        data = json.load(stream, object_hook=compact)
    require(
        sorted((i["id"], i["name"]) for i in data["categories"]) == VOCAB,
        "Wrong COCO vocabulary",
    )
    ids = selection(data, part)
    imgs = {i["id"]: i for i in data["images"]}
    info = [(k, imgs[k]["width"], imgs[k]["height"]) for k in ids]
    if not annotations:
        return info
    anns = {k: [] for k in ids}
    for ann in data["annotations"]:
        if ann["image_id"] in anns:
            anns[ann["image_id"]].append(ann)
    return info, anns


def adapter_for(checkpoint, device):
    a = load_model("field", checkpoint=checkpoint, device=device).adapter
    require(
        a.architecture == multi.WIDE_FORMAT
        and a.recipe["views"] == [[1.0, 0]]
        and a.recipe["quality"] == 1.0
        and not a.person
        and not a.net.training
        and [(c.category_id, c.name) for c in a.categories] == VOCAB,
        "Expected a single-view COCO-80 Field Wide checkpoint",
    )
    return a


def rgb_tensor(image, core=CORE):
    if image.mode != "RGB":
        raise ValueError("Expected RGB input")
    require(
        type(core) is int and core > 0 and core % 32 == 0 and core <= 1024,
        "Expected a multiple of 32 up to 1024",
    )
    size = tuple(max(1, round(n * core / max(image.size))) for n in image.size)
    resized = (
        image if size == image.size else image.resize(size, Image.Resampling.BILINEAR)
    )
    return size, next(decode.blocks(resized, core, 0))[1]


def read_frame(folder, k, w, h):
    with Image.open(folder / f"{k:012d}.jpg") as frame:
        require(frame.size == (w, h), "Mismatched COCO dimensions")
        return rgb_tensor(frame.convert("RGB"))


def point_grid(boxes, core=CORE):
    """Normalized [0,1] centres, left, top, right, bottom just inside each box."""
    low = boxes[..., :2]
    high = boxes[..., 2:]
    center = (low + high) * 0.5
    basis = boxes.new_tensor(
        [[0.0, 0.0], [-0.4, 0.0], [0.0, -0.4], [0.4, 0.0], [0.0, 0.4]]
    )
    return (center.unsqueeze(-2) + (high - low).unsqueeze(-2) * basis) / core


def sample_maps(maps, boxes, core=CORE):
    """Return one descriptor per point per level. Features stay aligned to pixel edges."""
    grid = point_grid(boxes, core) * 2 - 1
    sampled = []
    for level, width, step in zip(maps, CHANNELS, (4, 8, 16, 32), strict=True):
        if level.shape != (len(boxes), width, core // step, core // step):
            raise ValueError("Invalid feature pyramid")
        values = F.grid_sample(
            level, grid, mode="bilinear", padding_mode="border", align_corners=False
        )
        sampled.append(values.permute(0, 2, 3, 1).flatten(-2))
    return torch.cat(sampled, -1)


def candidates(outputs, sizes, steps, core=CORE):
    levels = [
        decode.decode(out, sizes, core, 0, step, 6 * step, 800)
        for out, step in zip(outputs, steps, strict=True)
    ]
    combined = torch.cat(levels, 1)
    ids = combined[:, :, 7].topk(800).indices
    return combined.gather(1, ids[:, :, None].expand(-1, -1, 8))


def seed_rows(raw, size, resized, recipe):
    selected = raw[raw[:, 7] > 0, :7].copy()
    selected[:, :4] = np.clip(selected[:, :4], 0, (*resized, *resized))
    selected[:, :4] = np.clip(
        selected[:, :4] * np.tile(np.asarray(size) / resized, 2), 0, (*size, *size)
    )
    selected = selected[(selected[:, 2:4] > selected[:, :2]).all(axis=1)]
    return prepare(selected, size, recipe)


@torch.inference_mode()
def extract(adapter, sizes, frames, core=CORE):
    """Exactly one feature pass, with no secondary views or target inputs."""
    resized, arrays = zip(*frames, strict=True)
    require(len(sizes) == len(resized), "Mismatched batch")
    require(
        all(x.shape == (core, core, 3) for x in arrays), "Different image tensor size"
    )
    model = adapter.net
    batch = torch.from_numpy(np.stack(arrays)).to(adapter.device).permute(0, 3, 1, 2)
    maps = model.features(batch)
    outputs = [h(p) for h, p in zip(model.heads, maps, strict=True)]
    raw = candidates(outputs, resized, model.steps, core).cpu().numpy()
    require(np.isfinite(raw).all(), "Nonfinite proposals")
    info = np.zeros((len(batch), KEPT, 6 + WIDTH), np.float32)
    coords = np.zeros((len(batch), KEPT, 4), np.float32)
    for i, (r, size, scaled) in enumerate(zip(raw, sizes, resized, strict=True)):
        d, x = seed_rows(r, size, scaled, adapter.recipe)
        info[i, : len(d), :6] = d
        info[i, : len(d), 6:] = x
        coords[i, : len(d)] = d[:, :4] * np.tile(np.asarray(scaled) / size, 2)
    descriptors = sample_maps(maps, torch.from_numpy(coords).to(adapter.device), core)
    visual = descriptors.half().cpu().numpy()
    require(
        np.isfinite(visual).all() and np.isfinite(info).all(), "Invalid decoder inputs"
    )
    return info, visual


def batches(images, frames, batch):
    with ThreadPoolExecutor(max_workers=4) as readers:
        for i in range(0, len(frames), batch):
            keys = frames[i : i + batch]
            rgb = list(readers.map(lambda r: read_frame(images, *r), keys))
            yield i, keys, rgb


def collect(args):
    require(0 < args.batch <= 32, "Invalid batch")
    data = records(args.root, args.part)
    a = adapter_for(args.parent, args.device)
    folder = args.output / args.part
    folder.mkdir(parents=True, exist_ok=False)
    n = len(data)
    visual = np.lib.format.open_memmap(
        folder / "visual.npy", "w+", np.float16, (n, KEPT, SIZE)
    )
    info = np.lib.format.open_memmap(
        folder / "queries.npy", "w+", np.float32, (n, KEPT, 6 + WIDTH)
    )
    start = time.monotonic()
    for i, subset, rgb in batches(args.train, data, args.batch):
        stop = i + len(subset)
        info[i:stop], visual[i:stop] = extract(a, [k[1:] for k in subset], rgb)
        if stop % 256 == 0 or stop == len(data) or i == 0:
            print(args.part, stop, n, round(time.monotonic() - start, 1), flush=True)
    visual.flush()
    info.flush()
    del visual, info
    require(sha(args.parent) == a.weights_sha256, "Changed network")
    meta = {
        "format": FORMAT,
        "split": args.part,
        "count": n,
        "selection": hashlib.sha256(encode(data)).hexdigest(),
        "parent": a.weights_sha256,
        "labels": TRAIN_SHA256,
        "batch": args.batch,
        "recipe": a.recipe,
        "device": args.device,
        "torch": str(torch.__version__),
        "hashes": {key: sha(folder / key) for key in ("visual.npy", "queries.npy")},
    }
    write_json(folder / "manifest.json", meta)


def cached(folder, part, keys):
    sub = folder / part
    meta = json.loads((sub / "manifest.json").read_bytes())
    require(
        meta["format"] == FORMAT
        and meta["split"] == part
        and meta["count"] == len(keys)
        and meta["selection"] == hashlib.sha256(encode(keys)).hexdigest()
        and meta["labels"] == TRAIN_SHA256,
        "Wrong split or cache",
    )
    values = []
    for file, width, dtype in (
        ("queries.npy", 6 + WIDTH, np.float32),
        ("visual.npy", SIZE, np.float16),
    ):
        require(sha(sub / file) == meta["hashes"][file], "Feature checksum mismatch")
        arr = np.load(sub / file, allow_pickle=False, mmap_mode="c")
        require(
            arr.dtype == dtype and arr.shape == (len(keys), KEPT, width),
            "Wrong feature shape",
        )
        values.append(torch.from_numpy(arr))
    return meta, *values


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "train", "parent", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--part", choices=("train", "dev", "reserve"), required=True)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="mps", choices=("cpu", "cuda", "mps"))
    torch.set_num_threads(3)
    collect(parser.parse_args())
