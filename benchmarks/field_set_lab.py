"""CPU-only learned set decoder screening. Only train2017 annotations are read."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from tools import fieldnext_split as split
from tools.night09 import encode, save, sha
from volokitin_vision import load_model
from volokitin_vision.detectors.field import decode

from . import field_dev
from .field51_cache import select

PARENT = "777991c5ec4273ffa0a0a4fb9cfc7be3d33ec94added161d08820c273b3fcf2a"
CACHE = "363ddedeb285b9c36f6e0fd386a5e9138a88fdf3146f435429e4234f3a2c82c3"
SEED = 5261
EPOCHS = 8
BATCH = 4096
GATE = "Advance best learned decoder if delta AP >= 0.20 and delta AP_S >= -0.20"
FORMAT = "vv-field-set/1"
ARMS = ("rank", "pool")


def check(ok, text):
    if not ok:
        raise ValueError(text)


def disjoint(train, dev):
    if (
        len(train) != len(set(train))
        or len(dev) != len(set(dev))
        or set(train) & set(dev)
    ):
        raise ValueError("Duplicate or overlapping train/dev IDs")


def verify(root, cache, parent):
    """Check ID membership from the image table before reading development annotations."""
    labels = root / "annotations/instances_train2017.json"
    manifest = json.loads((cache / "manifest.json").read_bytes())
    check(
        sha(parent) == manifest["checkpoint_sha256"] == PARENT
        and sha(labels) == manifest["labels_sha256"] == split.TRAIN_SHA256
        and sha(cache / "proposals.npy") == manifest["proposals_sha256"] == CACHE
        and manifest["split"] == "train2017"
        and manifest["categories"] == [list(v) for v in field_dev.VOCAB],
        "Unexpected cache, checkpoint or labels",
    )
    # Only read the immutable image table preceding the large annotations array.
    with labels.open() as f:
        start = f.read(64 * 1024 * 1024)
    images = json.JSONDecoder().raw_decode(
        start, start.index("[", start.index('"images"'))
    )[0]
    del start
    table = {"images": images}
    expected = select(table, "train2017", 8192)
    keys = [key for key, *_ in manifest["images"]]
    check(keys == [row["id"] for row in expected], "Unexpected training sample")
    dev = field_dev.partition(table)["dev"]
    disjoint(keys, dev)
    check(len(dev) == 512 and len(keys) == 8192, "Bad split size")
    return manifest, dev


def plan(args):
    manifest, dev = verify(args.root, args.cache, args.parent)
    record = {
        "train_manifest": sha(args.cache / "manifest.json"),
        "train": len(manifest["images"]),
        "dev_sha256": hashlib.sha256(encode(dev)).hexdigest(),
        "dev": len(dev),
        "parent": PARENT,
        "intersection": 0,
        "seed": SEED,
        "epochs": EPOCHS,
        "batch": BATCH,
        "arms": list(ARMS),
        "references": ["wide-rank", "raw"],
        "selection": "max AP then lexical arm",
        "criterion": GATE,
        "device": "cpu",
        "maxDets": 100,
        "native_scale": True,
    }
    return manifest, dev, record


@torch.inference_mode()
def collect(args):
    manifest, dev, record = plan(args)
    args.output.mkdir(parents=True, exist_ok=True)
    check(not (args.output / "plan.json").exists(), "Use a fresh output directory")
    save(args.output / "plan.json", record)
    print("SPLIT PASS", record, flush=True)
    ds = field_dev.prepare(args.root, "dev")
    check(list(ds.ids) == dev, "Changed development IDs")
    a = load_model("field", checkpoint=args.parent, device="cpu").adapter
    check(
        a.recipe == manifest["recipe"] and a.weights_sha256 == PARENT, "Parent mismatch"
    )
    path = args.output / "dev.npy"
    matrices = np.lib.format.open_memmap(
        path, mode="w+", dtype=np.float32, shape=(len(dev), 800, 7)
    )
    rows = []
    for i, key in enumerate(dev):
        details = ds.gt.imgs[key]
        with Image.open(args.train / f"{key:012d}.jpg") as im:
            frame = im.convert("RGB")
        check(
            frame.size == (details["width"], details["height"])
            and max(frame.size) <= 640,
            "Invalid photo",
        )
        p = decode.proposals(a.net, frame, limit=800)
        matrices[i, : len(p)] = p
        rows.append([key, *frame.size, len(p)])
        if i % 64 == 63:
            print("dev", i + 1, flush=True)
    matrices.flush()
    del matrices
    save(
        args.output / "dev.json",
        {"images": rows, "sha256": sha(path), "plan": sha(args.output / "plan.json")},
    )


def training_rows(args, manifest):
    from . import field_set as model

    records = manifest["images"]
    categories = [c[0] for c in manifest["categories"]]
    ann = {k: [] for k, *_ in records}

    def retain(d):
        if "image_id" in d and "bbox" in d:
            if d["image_id"] in ann:
                d.pop("segmentation", None)
                ann[d["image_id"]].append(d)
            return None
        return d

    with (args.root / "annotations/instances_train2017.json").open() as f:
        json.load(f, object_hook=retain)
    raw = np.load(args.cache / "proposals.npy", mmap_mode="r", allow_pickle=False)
    check(
        raw.shape == (len(records), model.LIMIT, 7) and raw.dtype == np.float32,
        "Changed raw inputs",
    )
    path = args.output / "train.npy"
    memory = np.lib.format.open_memmap(
        path,
        mode="w+",
        dtype=np.float32,
        shape=(sum(r[-1] for r in records), model.WIDTH + 4),
    )
    position = 0
    for i, (k, w, h, n) in enumerate(records, 1):
        p, boxes, x = model.inputs(raw[i - 1, :n], (w, h))
        y0 = model.ownership(p, p[:, :4], ann[k], categories)
        y1 = model.ownership(p, boxes, ann[k], categories)
        memory[position : position + n] = np.column_stack(
            (x, p[:, 4], p[:, 5] * p[:, 6], y0, y1)
        )
        position += n
        if i % 512 == 0:
            print("features", i, "/", len(records), flush=True)
    memory.flush()
    del memory
    save(
        args.output / "train.json",
        {
            "plan": sha(args.output / "plan.json"),
            "sha256": sha(path),
            "samples": position,
        },
    )
    return path


def verify_plan(args):
    m, dev, record = plan(args)
    check(
        json.loads((args.output / "plan.json").read_bytes()) == record,
        "Study plan changed",
    )
    return m, dev


def fit(args):
    from . import field_set as model

    manifest, _ = verify_plan(args)
    if not (args.output / "train.json").exists():
        training_rows(args, manifest)
    info = json.loads((args.output / "train.json").read_bytes())
    path = args.output / "train.npy"
    check(
        sha(path) == info["sha256"] and info["plan"] == sha(args.output / "plan.json"),
        "Changed features",
    )
    data = torch.from_numpy(np.load(path, allow_pickle=False, mmap_mode="c"))
    check(data.shape == (info["samples"], model.WIDTH + 4), "Bad feature shape")
    positive = (data[:, -2:] > 0).sum(0).tolist()
    print("positive", positive, flush=True)
    torch.default_generator.manual_seed(SEED)
    gen = torch.Generator().manual_seed(SEED)
    network = model.SetHead()
    opt = torch.optim.AdamW(network.parameters(), lr=0.003, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=0.00012)
    train_loss = []
    for epoch in range(EPOCHS):
        total = 0.0
        for ids in torch.randperm(len(data), generator=gen).split(BATCH):
            rows = data.index_select(0, ids)
            prediction = network(
                rows[:, : model.WIDTH], rows[:, -4].long(), rows[:, -3]
            )
            loss = model.objective(prediction, rows[:, -2:])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                network.parameters(), 5.0, error_if_nonfinite=True
            )
            opt.step()
            total += float(loss.detach()) * len(rows)
        schedule.step()
        train_loss.append(total / len(data))
        print("epoch", epoch + 1, train_loss[-1], flush=True)
    stats = {
        "format": FORMAT,
        "parent": PARENT,
        "plan": info["plan"],
        "train_sha256": info["sha256"],
        "loss": train_loss,
        "positive": positive,
        "samples": len(data),
        "parameters": sum(p.numel() for p in network.parameters()),
    }
    path = args.output / "head.pt"
    with path.open("xb") as f:
        torch.save({**stats, "state": network.state_dict()}, f)
    save(args.output / "fit.json", {**stats, "sha256": sha(path)})


def restore(folder, parent):
    from .field_set import SetHead

    expected = json.loads((folder / "fit.json").read_bytes())
    path = folder / "head.pt"
    check(sha(path) == expected["sha256"], "Set head digest mismatch")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    state = saved.pop("state")
    check(
        saved["format"] == FORMAT
        and saved["parent"] == parent
        and {**saved, "sha256": expected["sha256"]} == expected
        and saved["plan"] == sha(folder / "plan.json"),
        "Set head metadata mismatch",
    )
    net = SetHead()
    net.load_state_dict(state, strict=True)
    check(
        all(torch.isfinite(p).all() for p in net.parameters()), "Nonfinite set weights"
    )
    return net.requires_grad_(False).eval()


def choose(results):
    ref = results["wide-rank"]
    name = min(ARMS, key=lambda k: (-results[k]["AP"], k))
    ap = results[name]["AP"] - ref["AP"]
    small = results[name]["AP_S"] - ref["AP_S"]
    return {
        "selected": name,
        "delta_AP": ap,
        "delta_AP_S": small,
        "go": ap >= 0.20 and small >= -0.20,
    }


def duplicates(d):
    """Diagnostic only. This never changes the boxes scored by COCO."""
    from .field51_head import _iou

    v = d[d[:, 5] >= 0.25]
    pair = (_iou(v, v) >= 0.50) & (v[:, 4, None] == v[None, :, 4])
    return len(v), int(np.tril(pair, k=-1).any(1).sum())


@torch.inference_mode()
def evaluate(args):
    from contextlib import ExitStack
    from types import SimpleNamespace

    from .field_set import variants

    manifest, dev = verify_plan(args)
    ds = field_dev.prepare(args.root, "dev")
    folder = args.output
    info = json.loads((folder / "dev.json").read_bytes())
    path = folder / "dev.npy"
    check(
        info["plan"] == sha(folder / "plan.json")
        and sha(path) == info["sha256"]
        and [row[0] for row in info["images"]] == dev == list(ds.ids),
        "Changed development cache",
    )
    cache = np.load(path, mmap_mode="r", allow_pickle=False)
    check(
        cache.shape == (len(dev), 800, 7) and cache.dtype == np.float32,
        "Changed development dimensions",
    )
    model = restore(folder, PARENT)
    root = folder / "dev"
    root.mkdir(exist_ok=False)
    names = ("wide-rank", "raw", *ARMS)
    totals = {n: np.zeros(2, dtype=np.int64) for n in names}
    with ExitStack() as stack:
        streams = {}
        for name in names:
            sub = root / name
            sub.mkdir()
            streams[name] = stack.enter_context((sub / "predictions.jsonl").open("x"))
        for raw, (key, w, h, n) in zip(cache, info["images"], strict=True):
            image = ds.gt.imgs[key]
            check(
                (w, h) == (image["width"], image["height"]) and 0 <= n <= 800,
                "Unexpected cached frame",
            )
            results = variants(model, raw[:n], (w, h))
            # The only NMS call is the unmodified reference decoder.
            results["wide-rank"] = decode.combine(
                [raw[:n]], (w, h), manifest["recipe"]
            )[:100]
            for name, d in results.items():
                rows = field_dev._rows(key, SimpleNamespace(width=w, height=h), d)
                totals[name] += duplicates(d)
                print(
                    json.dumps({"id": key, "rows": rows}, allow_nan=False),
                    file=streams[name],
                )
    stats = {}
    for name in names:
        stream = root / name / "predictions.jsonl"
        with stream.open() as f:
            rows = [row for line in f for row in json.loads(line)["rows"]]
        metrics, per_class = field_dev._score(ds.gt, rows)
        stats[name] = metrics
        count, repeat = map(int, totals[name])
        report = {
            **field_dev.describe(ds),
            "name": name,
            "metrics": metrics,
            "by_category": per_class,
            "parent": PARENT,
            "head_sha256": sha(folder / "head.pt") if name in ARMS else None,
            "maxDets": 100,
            "predictions_sha256": sha(stream),
            "above_025": count,
            "same_class_overlap_050": repeat,
        }
        save(root / name / "report.json", report)
        print(name, metrics, "overlap", repeat, "/", count, flush=True)
    decision = choose(stats)
    save(root / "summary.json", {"stats": stats, **decision})
    print(decision, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("collect", "fit", "evaluate"))
    for name in ("root", "cache", "parent", "output", "train"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    if args.stage == "collect":
        collect(args)
    elif args.stage == "fit":
        fit(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
