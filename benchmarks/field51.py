"""Fit and independently evaluate a residual quality head on frozen VV Field proposals."""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from volokitin_vision import load_model
from volokitin_vision.detectors.field import decode
from volokitin_vision.detectors.field.net import digest
from volokitin_vision.export import write_json
from volokitin_vision.images import open_rgb

from .field32_bootstrap import VAL_SHA, require
from .field32_coco import score
from .field51_cache import LIMIT, SEED, select
from .field51_head import WIDTH, Head, features
from .field51_targets import targets

FORMAT = "vv-field-quality/1"
TRAIN_SHA = "610fce4944abdeb15354cc765333805529359d12d88f2f711393ca586901d01d"
KEPT = 150
EPOCHS = 8
BATCH = 2048


def read_cache(root, cache, split):
    """Check split membership, dimensions and provenance before reading the candidates."""
    path = cache / split
    manifest = json.loads((path / "manifest.json").read_bytes())
    labels = root / "annotations" / f"instances_{split}.json"
    label_hash = digest(labels)
    require(manifest["split"] == split and manifest["seed"] == SEED, "Unexpected split")
    require(manifest["labels_sha256"] == label_hash, "Changed annotations")
    require(
        label_hash == {"train2017": TRAIN_SHA, "val2017": VAL_SHA}[split],
        f"Expected COCO {split} annotations",
    )
    recipe = decode.checked(manifest["recipe"])
    require(
        recipe["views"] == [[1.0, 0]] and recipe["quality"] == 1.0,
        "Expected one native view",
    )
    data = json.loads(labels.read_bytes())
    cats = sorted([c["id"], c["name"]] for c in data["categories"])
    require(cats == manifest["categories"] and len(cats) == 80, "Category mismatch")
    records = manifest["images"]
    images = select(data, split, len(records))
    for (key, w, h, count), im in zip(records, images, strict=True):
        require(
            (key, w, h) == (im["id"], im["width"], im["height"])
            and type(count) is int
            and 0 <= count <= LIMIT,
            "Wrong image or proposal count",
        )
    path = path / "proposals.npy"
    require(digest(path) == manifest["proposals_sha256"], "Changed proposals")
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    require(
        array.shape == (len(records), LIMIT, 7) and array.dtype == np.float32,
        "Unexpected cache format",
    )
    return manifest, array, data


def prepare(rows, size, recipe):
    """Reuse the frozen NMS, box votes, ordering and clipping for both arms."""
    det, ref = decode.prepare(rows, recipe["quality"], recipe["iou"])
    det = decode.refine(det, ref, recipe["quality"], recipe["vote"], recipe["power"])
    det[:, :4] = np.clip(det[:, :4], 0, (*size, *size))
    det = det[(det[:, 2:4] > det[:, :2]).all(axis=1) & (det[:, 5] > 0)][:KEPT]
    return det, features(det, ref, size)


def samples(manifest, cache):
    for (key, w, h, count), raw in zip(manifest["images"], cache, strict=True):
        yield key, *prepare(raw[:count], (w, h), manifest["recipe"])


def train_set(manifest, cache, data):
    annotations = defaultdict(list)
    keys = {row[0] for row in manifest["images"]}
    for a in data["annotations"]:
        if a["image_id"] in keys:
            annotations[a["image_id"]].append(a)
    ids = tuple(c[0] for c in manifest["categories"])
    records = []
    for key, d, x in samples(manifest, cache):
        y = targets(d, annotations[key], ids)
        records.append(np.column_stack((x, d[:, 4:6], y))[y >= 0])
    rows = torch.from_numpy(np.concatenate(records))
    require(
        len(rows) > 0 and torch.isfinite(rows).all().item(), "No usable training data"
    )
    return (
        rows[:, :WIDTH].contiguous(),
        rows[:, -3].long(),
        rows[:, -2].contiguous(),
        rows[:, -1].contiguous(),
    )


def optimize(batch, epochs=EPOCHS):
    torch.manual_seed(SEED)
    head = Head(WIDTH)
    optim = torch.optim.AdamW(head.parameters(), lr=0.003, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optim, epochs, eta_min=0.0002)
    truth = batch[-1]
    require(bool((truth > 0).any()), "No positive training samples")
    history = []
    for epoch in range(epochs):
        total = 0.0
        for idx in torch.randperm(len(truth)).split(BATCH):
            x, cls, conf, y = (v[idx] for v in batch)
            optim.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(head(x, cls, conf), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                head.parameters(), 5.0, error_if_nonfinite=True
            )
            optim.step()
            total += loss.item() * len(idx)
        history.append(total / len(truth))
        print("epoch", epoch + 1, "loss", history[-1], flush=True)
        schedule.step()
    return head.eval(), history


def fit(args):
    manifest, cache, data = read_cache(args.root, args.cache, "train2017")
    args.output.mkdir(parents=True, exist_ok=False)
    batch = train_set(manifest, cache, data)
    del data
    head, history = optimize(batch)
    extra = sum(p.numel() for p in head.parameters())
    stats = {
        "format": FORMAT,
        "parent_sha256": manifest["checkpoint_sha256"],
        "recipe": manifest["recipe"],
        "train_manifest_sha256": digest(args.cache / "train2017/manifest.json"),
        "train_images": len(manifest["images"]),
        "proposals": len(batch[-1]),
        "positive": int((batch[-1] > 0).sum()),
        "seed": SEED,
        "loss": history,
        "trainable": extra,
        "parameters": extra + manifest["parameters"],
    }
    path = args.output / "head.pt"
    with path.open("xb") as f:
        torch.save({**stats, "state": head.state_dict()}, f)
    write_json(args.output / "fit.json", {**stats, "sha256": digest(path)})


def restore(path, parent_sha256, recipe):
    record = torch.load(path, map_location="cpu", weights_only=True)
    require(
        record["format"] == FORMAT
        and record["parent_sha256"] == parent_sha256
        and record["recipe"] == recipe,
        "Quality head and parent checkpoint do not match",
    )
    head = Head(WIDTH)
    head.load_state_dict(record["state"], strict=True)
    require(
        all(torch.isfinite(p).all() for p in head.parameters()), "Invalid head weights"
    )
    return head.eval()


@torch.inference_mode()
def rerank(head, d, x):
    if not len(d):
        return d.copy()
    logits = head(
        torch.from_numpy(x), torch.from_numpy(d[:, 4]).long(), torch.from_numpy(d[:, 5])
    )
    out = d.copy()
    out[:, 5] = logits.sigmoid().numpy()
    require(np.isfinite(out).all(), "Nonfinite scores")
    return out[np.argsort(-out[:, 5], kind="stable")]


def coco_rows(key, d, ids, limit=100):
    return [
        {
            "image_id": key,
            "category_id": ids[int(cls)],
            "bbox": [x, y, r - x, b - y],
            "score": s,
        }
        for x, y, r, b, cls, s in d[:limit].tolist()
        if s > 0
    ]


def evaluate(args):
    from pycocotools.coco import COCO

    manifest, cache, data = read_cache(args.root, args.cache, "val2017")
    head = restore(args.head, manifest["checkpoint_sha256"], manifest["recipe"])
    ids = [row[0] for row in manifest["categories"]]
    parents = args.output / "parent"
    fixed = args.output / "fixed100"
    learned = args.output / "learned"
    args.output.mkdir(parents=True, exist_ok=False)
    parents.mkdir()
    fixed.mkdir()
    learned.mkdir()
    elapsed = time.monotonic()
    with (
        (parents / "predictions.jsonl").open("x") as a,
        (learned / "predictions.jsonl").open("x") as b,
        (fixed / "predictions.jsonl").open("x") as c,
    ):
        for key, d, x in samples(manifest, cache):
            for dest, sorted_d in (
                (a, d),
                (b, rerank(head, d, x)),
                (c, rerank(head, d[:100], x[:100])),
            ):
                print(
                    json.dumps(
                        {"id": key, "rows": coco_rows(key, sorted_d, ids)},
                        allow_nan=False,
                    ),
                    file=dest,
                )
    print("Both streams ready", round(time.monotonic() - elapsed, 1), flush=True)
    gt = COCO()
    gt.dataset = data
    gt.createIndex()
    for folder in (parents, learned, fixed):
        stream = folder / "predictions.jsonl"
        with stream.open() as f:
            rows = [r for line in f for r in json.loads(line)["rows"]]
        classes = []
        metrics = score(gt, rows, category=None, breakdown=classes)
        del rows
        parent = manifest["checkpoint_sha256"]
        result = {
            "category": "COCO-80",
            "maxDets": 100,
            "frames": len(data["images"]),
            "device": manifest["device"],
            "val_manifest_sha256": digest(args.cache / "val2017/manifest.json"),
            "selection": folder.name,
            "recipe": manifest["recipe"],
            "labels_sha256": VAL_SHA,
            "predictions_sha256": digest(stream),
            "checkpoint_sha256": parent if folder == parents else digest(args.head),
            "parent_sha256": parent,
            "metrics": metrics,
            "by_category": classes,
            "parameters": manifest["parameters"]
            + (sum(p.numel() for p in head.parameters()) if folder != parents else 0),
        }
        write_json(folder / "report.json", result)
        print(folder.name, metrics, flush=True)


def live(adapter, head, image):
    rows = decode.proposals(adapter.net, image, limit=LIMIT)
    if head is None:
        return decode.combine([rows], image.size, adapter.recipe)[:100]
    d, x = prepare(rows, image.size, adapter.recipe)
    return rerank(head, d, x)[:100]


def predict(args):
    """Replay the same inference on an uncached COCO-size input, without labels."""
    adapter = load_model(
        "field", checkpoint=args.checkpoint, device=args.device
    ).adapter
    head = restore(args.head, adapter.weights_sha256, adapter.recipe)
    with open_rgb(args.image) as image:
        ids = [c.category_id for c in adapter.categories]
        print(
            json.dumps(
                coco_rows(args.image_id, live(adapter, head, image), ids),
                allow_nan=False,
            )
        )


def time_views(args):
    """Time one loaded forward, alternating the order of the variants."""
    from PIL import Image

    from .field32_speed import summarize

    adapter = load_model(
        "field", checkpoint=args.checkpoint, device=args.device
    ).adapter
    learned = restore(args.head, adapter.weights_sha256, adapter.recipe)
    paths = sorted((args.root / "val2017").glob("*.jpg"))
    require(len(paths) == 5000, "Expected val2017")
    arms = [("parent", None), ("learned", learned)]
    times = {key: [] for key, _ in arms}
    for r in range(2):
        for i, path in enumerate(paths[:4] + paths[:128]):
            with Image.open(path) as raw:
                rgb = raw.convert("RGB")
            for name, head in arms[:: 1 if (r + i) % 2 == 0 else -1]:
                adapter.synchronize()
                start = time.perf_counter()
                live(adapter, head, rgb)
                adapter.synchronize()
                if i >= 4:
                    times[name].append(time.perf_counter() - start)
    print(
        json.dumps(
            {
                "parent_sha256": adapter.weights_sha256,
                "head_sha256": digest(args.head),
                "device": adapter.device,
                "torch": torch.__version__,
                "summary": {name: summarize(t) for name, t in times.items()},
                "seconds": times,
            },
            allow_nan=False,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    for name, func in (
        ("fit", fit),
        ("evaluate", evaluate),
        ("predict", predict),
        ("time", time_views),
    ):
        sub = commands.add_parser(name)
        sub.set_defaults(func=func)
        if func in (fit, evaluate):
            for key in ("root", "cache", "output"):
                sub.add_argument("--" + key, type=Path, required=True)
        if func in (evaluate, predict, time_views):
            sub.add_argument("--head", type=Path, required=True)
        if func == time_views:
            sub.add_argument("--root", type=Path, required=True)
        if func == predict:
            sub.add_argument("--image", type=Path, required=True)
            sub.add_argument("--image-id", type=int, default=1)
        if func in (predict, time_views):
            sub.add_argument("--checkpoint", type=Path, required=True)
            sub.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.func(args)


if __name__ == "__main__":
    main()
