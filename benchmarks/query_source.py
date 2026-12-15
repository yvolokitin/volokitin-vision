"""Checked intermediate tensors for a VV query head with a D-FINE-S initialization."""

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

from tools import fieldnext_split as split
from tools.night09 import encode, sha
from volokitin_vision.export import write_json

from .field32_bootstrap import require
from .field_dev import VOCAB, _score, partition, prepare

REVISION = "2b548d12a7623d674bb2aa2bf24022ce090b7736"
WEIGHTS = "8ff4a8332cf9507209fa443058d00752ebfede3f8cb497b91d4238369e3a57f7"
CONFIG = "a8e3c1ecda6040f54c27834b3f79c0d05181c77a70555262228924cec2aee59e"
ORIGIN = "ustc-community/dfine-small-obj2coco"
SEED = 5201
WIDTH = 256 + 256 + 132 + 4 + 4 + 80
IDS = [cid for cid, _name in VOCAB]


def load_source(folder, device):
    from transformers import DFineForObjectDetection

    require(
        sha(folder / "model.safetensors") == WEIGHTS
        and sha(folder / "config.json") == CONFIG,
        "Wrong D-FINE-S source",
    )
    model, issues = DFineForObjectDetection.from_pretrained(
        folder,
        local_files_only=True,
        use_safetensors=True,
        trust_remote_code=False,
        output_loading_info=True,
    )
    require(not any(issues.values()), "Incomplete D-FINE-S initialization")
    net = model.model
    require(
        sum(p.numel() for p in net.parameters()) == 10309605,
        "Unexpected D-FINE-S layout",
    )
    return net.requires_grad_(False).eval().to(device)


def read_image(path, side):
    with Image.open(path) as im:
        photo = im.convert("RGB")
    pixels = photo.resize((side, side), Image.Resampling.BILINEAR)
    return photo.size, np.asarray(pixels)


def pixel_values(arr, device):
    return (
        torch.from_numpy(np.stack(arr))
        .permute(0, 3, 1, 2)
        .contiguous()
        .to(device)
        .float()
        .div_(255)
    )


def parts(x):
    return x.split((256, 256, 132, 4, 4, 80), -1)


def decoder_states(output):
    states = output.intermediate_hidden_states
    require(
        states.ndim == 4
        and states.shape[0] == 3
        and states.shape[2:] == (300, 256)
        and torch.equal(states[-1], output.last_hidden_state),
        "Expected [layer, batch, query, channel] decoder states",
    )
    return states[-1], states[-2]


def pack(output):
    features = torch.cat(
        [
            *decoder_states(output),
            output.intermediate_predicted_corners[:, -1],
            output.initial_reference_points[:, -1],
            output.intermediate_reference_points[:, -1],
            output.intermediate_logits[:, -1],
        ],
        -1,
    )
    require(features.shape[1:] == (300, WIDTH), "Unexpected intermediate tensors")
    return features


def xyxy(boxes):
    c = boxes[..., :2]
    h = boxes[..., 2:] * 0.5
    return torch.cat([c - h, c + h], -1).clamp(0, 1)


def detections(key, size, logits, boxes):
    """Emit the best 100 query/class pairs per image, in original COCO coordinates."""
    require(
        logits.shape == (len(boxes), 80)
        and boxes.shape == (len(boxes), 4)
        and len(boxes) > 0,
        "Invalid query detections",
    )
    require(
        torch.isfinite(logits).all() and torch.isfinite(boxes).all(),
        "Nonfinite query output",
    )
    scores = logits.sigmoid().flatten()
    pixels = xyxy(boxes) * boxes.new_tensor(size * 2)
    pixels[:, 2:] -= pixels[:, :2]
    order = scores.argsort(stable=True, descending=True)
    order = order[(pixels[:, 2:] > 0).all(1)[order // 80]][:100]
    return [
        {
            "image_id": key,
            "category_id": IDS[i % 80],
            "score": float(scores[i]),
            "bbox": pixels[i // 80].tolist(),
        }
        for i in order.tolist()
    ]


def sample(data, part, count=None):
    if part in ("dev", "reserve"):
        return partition(data)[part]
    require(
        part == "train" and count and 0 < count <= 115753, "Expected a training count"
    )
    blocked = set(split.holdout_ids(data)) | split.DEMO_IDS
    pool = sorted(row["id"] for row in data["images"] if row["id"] not in blocked)
    return random.Random(SEED).sample(pool, count)


def training_data(root):
    path = root / "annotations/instances_train2017.json"
    require(sha(path) == split.TRAIN_SHA256, "Expected original train2017 annotations")
    with path.open() as stream:
        return json.load(stream, object_hook=without_masks)


def without_masks(row):
    row.pop("segmentation", None)
    return row


def batches(ids, train, side, batch):
    with ThreadPoolExecutor(4) as readers:
        for i in range(0, len(ids), batch):
            keys = ids[i : i + batch]
            paths = [train / f"{k:012d}.jpg" for k in keys]
            photos = readers.map(read_image, paths, [side] * len(keys))
            sizes, arrays = zip(*photos, strict=True)
            yield keys, sizes, arrays


@torch.inference_mode()
def cache(args, net, ids, images, side, gt):
    folder = args.output / f"{args.part}-{side}"
    folder.mkdir(exist_ok=False, parents=True)
    n = args.train_queries if args.part == "train" else 300
    path = folder / "queries.npy"
    memory = np.lib.format.open_memmap(
        path, mode="w+", dtype=np.float32, shape=(len(ids), n, WIDTH)
    )
    start = time.monotonic()
    cursor = 0
    predictions = []
    for keys, sizes, arrays in batches(ids, args.train, side, args.batch):
        values = pack(net(pixel_values(arrays, args.device))).cpu()
        require(torch.isfinite(values).all(), "Nonfinite features")
        for key, size, x in zip(keys, sizes, values, strict=True):
            info = images[key]
            require(
                info["file_name"] == f"{key:012d}.jpg"
                and size == (info["width"], info["height"]),
                "Changed image dimensions",
            )
            if gt is not None:
                predictions.extend(detections(key, size, x[:, -80:], x[:, -84:-80]))
            if n < 300:
                x = x[x[:, -80:].amax(1).argsort(descending=True, stable=True)[:n]]
            memory[cursor] = x.numpy()
            cursor += 1
        if cursor % 256 == 0 or cursor == len(ids):
            print(
                args.part,
                side,
                cursor,
                len(ids),
                round(time.monotonic() - start, 2),
                flush=True,
            )
    memory.flush()
    del memory
    require(cursor == len(ids), "Incomplete cache")
    report = {
        "origin": WEIGHTS,
        "part": args.part,
        "ids": ids,
        "side": side,
        "queries": n,
        "batch": args.batch,
        "device": args.device,
        "width": WIDTH,
        "torch": str(torch.__version__),
        "labels": split.TRAIN_SHA256,
        "sha256": sha(path),
        "id_digest": hashlib.sha256(encode(ids)).hexdigest(),
    }
    if gt is not None:
        metrics, per_class = _score(gt, predictions)
        report.update(metrics=metrics, by_category=per_class)
        print("control", side, metrics, flush=True)
    write_json(folder / "manifest.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "train", "output", "origin"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--part", choices=("train", "dev", "reserve"), required=True)
    parser.add_argument("--count", type=int, default=12288)
    parser.add_argument("--train-queries", type=int, choices=(100, 300), default=300)
    parser.add_argument("--side", type=int, nargs="+", required=True)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="mps")
    args = parser.parse_args()
    require(
        args.batch > 0 and all(320 <= v <= 1280 and v % 32 == 0 for v in args.side),
        "Bad shape",
    )
    torch.set_num_threads(2)
    net = load_source(args.origin, args.device)
    if args.part == "train":
        data = training_data(args.root)
        ids = sample(data, args.part, args.count)
        images = {r["id"]: r for r in data["images"]}
        del data
        gt = None
    else:
        ds = prepare(args.root, args.part)
        gt = ds.gt
        ids = list(ds.ids)
        images = gt.imgs
    for side in args.side:
        cache(args, net, ids, images, side, gt)


if __name__ == "__main__":
    main()
