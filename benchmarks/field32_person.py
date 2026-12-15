"""Field transfer with fixed sampling proportions from explicitly named training splits.

Validation is deliberately absent. Use field32_trial native for evaluation in
a separate process. Keep a person-only COCO transfer separate from aerial-only
runs in reports.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import tempfile
import time
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from volokitin_vision.datasets.coco import _load_split, pixel_digest, read_frame
from volokitin_vision.detectors.field import VIS_NAMES, multi, net
from volokitin_vision.detectors.field.sample import sample
from volokitin_vision.detectors.field.train import transfer, update

from . import data17
from .fit_field32 import average_weights, dump, heldout

# Ten draws per optimizer step, each independently sampled. Aerial
# corpora are orders of magnitude smaller than the public training sets.
PLANS = {
    "coco80": ("coco80",) * 10,
    "aerial": ("vis",) * 6 + ("uav",) * 2 + ("sea",) * 2,
    "general": ("vis",) * 3 + ("coco",) * 6 + ("background",),
    "mixed": ("vis",) * 4 + ("coco",) * 3 + ("background", "uav", "sea"),
}
ZOOMS = {
    "uav": (-0.4, 1.65),
    "sea": (-0.85, 0.85),
    "vis": (-0.9, 1.25),
    "coco": (-0.95, 0.5),
    "background": (-0.5, 0.5),
}


def aerial(root, domain, cache):
    categories, frames = _load_split(root / domain / "train")
    if [(c.category_id, c.name) for c in categories] != [(1, "person")]:
        raise ValueError("Expected training labels for person")
    cache.mkdir(parents=True, exist_ok=True)
    records = []
    for frame in frames:
        key = domain + "-" + str(frame.image_id)
        with read_frame(frame.path) as rgb:
            if pixel_digest(rgb) != frame.pixel_sha256:
                raise ValueError("Training pixels changed")
            np.save(cache / (key + ".npy"), np.asarray(rgb))
        records.append(data17.Frame(key, frame.path, (), frame.boxes, (), ()))
    return records


# Source IDs for the 25 training images and both composite canvases of the
# CLI demonstration. Keep every constituent out of detector pretraining.
DEMO_IDS = frozenset(
    (
        149,
        328,
        641,
        165,
        192,
        322,
        326,
        360,
        370,
        382,
        415,
        428,
        431,
        436,
        459,
        471,
        474,
        510,
        529,
        569,
        572,
        589,
        623,
        625,
        9,
        74,
        260,
        86,
        36,
        531,
        419,
        61,
        136,
        151,
    )
)


def coco(root, folder):
    """The full official train2017 split. Count non-crowd person boxes only."""
    data = json.loads((root / "annotations/instances_train2017.json").read_bytes())
    if not any(k["id"] == 1 and k["name"] == "person" for k in data["categories"]):
        raise ValueError("Wrong COCO labels")
    images = {k["id"]: k["file_name"] for k in data["images"]}
    if len(images) != 118287 or any(
        name != f"{k:012d}.jpg" or not (folder / name).is_file()
        for k, name in images.items()
    ):
        raise ValueError("Need full train2017")
    persons = defaultdict(list)
    ignored = defaultdict(list)
    for row in data["annotations"]:
        if row["category_id"] != 1:
            continue
        x, y, w, h = row["bbox"]
        if w <= 0 or h <= 0:
            continue
        box = (x, y, x + w, y + h)
        if row.get("iscrowd"):
            ignored[row["image_id"]].append(box)
        else:
            persons[row["image_id"]].append((1, box))
    positive = []
    negative = []
    for k, name in sorted(images.items()):
        if k in DEMO_IDS:
            continue
        boxes = tuple(persons.get(k, ()))
        record = data17.Frame(
            name, folder / name, (), boxes, tuple(ignored.get(k, ())), ()
        )
        (positive if boxes else negative).append(record)
    return positive, negative


def load(args):
    groups = {
        "vis": [
            replace(f, boxes=tuple((1, xy) for k, xy in f.boxes if k in (1, 2)))
            for f in data17.read_split(args.root, "train")
            if not heldout(f)
        ]
    }
    if "sea" in PLANS[args.plan]:
        for domain in ("sea", "uav"):
            groups[domain] = aerial(args.native, domain, args.output / "cache")
    if "coco" in PLANS[args.plan]:
        groups["coco"], groups["background"] = coco(args.root, args.coco)
    return groups


def cache_folder(args, domain):
    if domain in ("sea", "uav"):
        return args.output / "cache"
    if domain == "vis":
        return args.cache
    return None


def fingerprint(groups, args):
    sha = hashlib.sha256()
    for domain, frames in sorted(groups.items()):
        cache = cache_folder(args, domain)
        for f in frames:
            if cache:
                sha.update(net.digest(cache / (f.name + ".npy")).encode())
            sha.update(
                json.dumps(
                    [domain, f.name, f.boxes, f.ignored, net.digest(f.path)],
                    separators=(",", ":"),
                ).encode()
            )
    return sha.hexdigest()


def batches(args, groups, encoder, start):
    def make(index):
        rng = random.Random(args.seed * 1000000000 + index)
        samples = []
        for domain in PLANS[args.plan]:
            f = rng.choice(groups[domain])
            cache = cache_folder(args, domain)
            zoom_range = ZOOMS[domain]
            if domain == "coco" and rng.random() < 0.75:
                # Favor complete bodies even for large foreground subjects.
                index = rng.randrange(len(f.boxes))
                box = f.boxes[index][1]
                width = max(box[2] - box[0], box[3] - box[1])
                min_raw = math.ceil(width * 1.35)
                raw = max(min_raw, round(args.side / 2 ** rng.uniform(*zoom_range)))
                # Preserve native aspect ratio and use original JPEG orientation.
                from PIL import Image

                with Image.open(f.path) as im:
                    rgb = im.convert("RGB")
                effective = math.log2(args.side / raw)
                samples.append(
                    sample(
                        f,
                        args.side,
                        rng,
                        image=rgb,
                        encoder=encoder,
                        classes=1,
                        focus=box,
                        priority=index,
                        zoom_range=(effective, effective),
                    )
                )
                continue
            samples.append(
                sample(
                    f,
                    args.side,
                    rng,
                    cache,
                    encoder=encoder,
                    classes=1,
                    zoom_range=zoom_range,
                )
            )
        return samples

    with ThreadPoolExecutor(args.workers) as pool:
        q = deque()
        for i in range(start, args.steps):
            q.append(pool.submit(make, i))
            if len(q) >= args.workers + 2:
                yield q.popleft().result()
        while q:
            yield q.popleft().result()


def _replace_text(path, text):
    """Publish a complete file in one rename, retaining the normal umask."""
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        with staged.open("x", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(staged, path)


def _resume_log(path, checkpoint):
    """Keep only committed steps. Exclude downtime and discarded updates."""
    if not path.exists():
        return 0.0
    rows = []
    with path.open("rb") as stream:
        for line in stream:
            if not line.endswith(b"\n"):  # process stopped during a write
                break
            row = json.loads(line)
            step = row["step"]
            if type(step) is not int or step < 1:
                raise ValueError("Invalid training log step")
            # Old versions appended after a restart without trimming the tail.
            while rows and rows[-1]["step"] >= step:
                rows.pop()
            if step <= checkpoint:
                rows.append(row)
    elapsed = offset = 0.0
    for row in rows:
        seconds = row["seconds"]
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError("Invalid training log time")
        if seconds + offset < elapsed:  # legacy restart with a fresh timer
            offset = elapsed
        elapsed = row["seconds"] = offset + seconds
    _replace_text(
        path, "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows)
    )
    return elapsed


def train(args):
    if getattr(args, "coco_crops", None) is not None and args.plan != "coco80":
        raise ValueError("--coco-crops is only supported by the coco80 plan")
    if (
        args.steps < 1
        or args.save < 1
        or args.workers < 1
        or args.side < 128
        or args.side % 32
        or not math.isfinite(args.lr)
        or args.lr <= 0
    ):
        raise ValueError("Invalid training schedule")
    folder = args.output
    folder.mkdir(parents=True, exist_ok=args.resume)
    torch.manual_seed(args.seed)
    ck = net.load_record(args.checkpoint)
    source = net.build(ck)
    architecture = ck["format"]
    compact = getattr(args, "compact", False)
    rank_mix = getattr(args, "rank_mix", 0.0)
    bf16 = getattr(args, "bf16", False)
    finish = getattr(args, "finish", 0)
    if not 0 <= rank_mix <= 1 or (rank_mix and not compact):
        raise ValueError("Use --compact and a rank mix in [0, 1]")
    if not 0 <= finish <= args.steps or (
        (compact or finish or bf16)
        and (args.plan != "coco80" or not isinstance(source, multi.Multi))
    ):
        raise ValueError("Invalid COCO-80 schedule or architecture")
    if getattr(args, "wide", False):
        source = multi.widen(source)
        architecture = multi.WIDE_FORMAT
    if args.plan == "coco80":
        from . import field32_all

        groups, names, ids = field32_all.read(args, DEMO_IDS)
        if source.names not in (VIS_NAMES, names):
            raise ValueError("Expected VisDrone or COCO-80 weights")
        if source.names == names and list(ck.get("category_ids", ())) != ids:
            raise ValueError("Wrong COCO category IDs")
        stream = field32_all.batches
    else:
        if source.names not in (VIS_NAMES, ("person",)):
            raise ValueError("Unexpected label vocabulary")
        if args.smoke or args.subset:
            raise ValueError("Subset mode is only for COCO80")
        groups = load(args)
        names = ("person",)
        ids = [1]
        stream = batches
    counts = {k: [len(v), sum(len(f.boxes) for f in v)] for k, v in groups.items()}
    keys = {
        k: str(v) if isinstance(v, Path) else v
        for k, v in vars(args).items()
        if k not in ("workers", "resume")
    }
    options = dict(
        **keys,
        sha256=net.digest(args.checkpoint),
        training=counts,
        manifest=fingerprint(groups, args),
        domains=list(PLANS[args.plan]),
        category_ids=ids,
        names=names,
    )
    print(options, flush=True)
    if not args.resume:
        with (folder / "options.json").open("x") as out:
            json.dump(options, out, indent=2)
    model = (
        transfer(source, names)
        .to(args.device, memory_format=torch.channels_last)
        .train()
    )
    model.stem.requires_grad_(False).eval()
    encoder = (
        multi.encoder(model, compact=compact)
        if isinstance(model, multi.Multi)
        else net.labels
    )
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    levels = [[], []]
    for k, p in model.named_parameters():
        if p.requires_grad:
            levels[int(not k.startswith(("mid.", "deep.")))].append(p)
    opt = torch.optim.AdamW(
        [{"params": part} for part in levels],
        lr=args.lr,
        weight_decay=0.01,
        foreach=False,
        fused=bool(bf16 and str(args.device).startswith("cuda")),
    )
    start = 0
    log_path = folder / "loss.jsonl"
    elapsed = 0.0
    if args.resume:
        r = torch.load(folder / "resume.pt", map_location="cpu", weights_only=True)
        if r["options"] != options:
            raise ValueError("Different training configuration")
        model.load_state_dict(r["state"])
        opt.load_state_dict(r["opt"])
        ema.load_state_dict(r["ema"])
        start = r["step"]
        if type(start) is not int or not 1 <= start <= args.steps:
            raise ValueError("Invalid training snapshot step")
        elapsed = _resume_log(log_path, start)
    last = folder / f"step-{args.steps}.pt"
    t = time.monotonic()
    with log_path.open("a") as log:
        for i, samples in enumerate(stream(args, groups, encoder, start), start):
            step = i + 1
            base = (
                args.lr
                * min(1.0, 0.1 + step / min(200, args.steps * 0.1))
                * (0.12 + 0.88 * (1 + math.cos(math.pi * i / args.steps)) / 2)
            )
            for g, m in zip(opt.param_groups, (0.18, 1.0), strict=True):
                g["lr"] = base * m
            value = update(
                model, samples, opt, compact=compact, bf16=bf16, rank_mix=rank_mix
            )
            if not math.isfinite(value):
                raise ValueError("Non-finite training loss")
            if step % 4 == 0 or step == args.steps:
                average_weights(ema, model, 0.96 * (1 - math.exp(-step / 160)))
            saving = step % args.save == 0 or step == args.steps
            if saving or step % 25 == 0 or step == start + 1:
                row = json.dumps(
                    {
                        "step": step,
                        "loss": value,
                        "lr": base,
                        "seconds": elapsed + (time.monotonic() - t),
                    }
                )
                print(row, file=log, flush=True)
                print(row, flush=True)
            if saving:
                # The corresponding journal entry must precede the optimizer snapshot.
                os.fsync(log.fileno())
                record = {
                    "format": architecture,
                    "names": model.names,
                    "step": ck["step"] + step,
                    "state": (
                        ema if step % 4 == 0 or step == args.steps else model
                    ).state_dict(),
                    "category_ids": ids,
                    "parent_sha256": options["sha256"],
                }
                if hasattr(args, "trial_id"):
                    record["trial_id"] = args.trial_id
                dump(folder / f"step-{step}.pt", record)
                dump(
                    folder / "resume.pt",
                    {
                        "options": options,
                        "step": step,
                        "state": model.state_dict(),
                        "ema": ema.state_dict(),
                        "opt": opt.state_dict(),
                    },
                )
    sha = net.digest(last)
    # This fixed rule never uses evaluation annotations. Three image scales
    # cover large foreground people and densely packed aerial subjects.
    params = {"quality": 1.0, "iou": 0.52, "vote": 0.6, "power": 3.0}
    recipes = {
        "sha256": sha,
        "fast": dict(views=[(1.0, 0)], **params),
        "quality": dict(
            views=[(0.55, 0), (1.0, 0), (1.0, 1), (1.8, 0), (1.8, 1)], **params
        ),
    }
    _replace_text(folder / "recipe.json", json.dumps(recipes, indent=2))
    print("done", sha, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "native", "coco", "output", "cache", "checkpoint"):
        parser.add_argument(
            "--" + key, type=Path, required=key in ("root", "checkpoint", "output")
        )
    parser.add_argument("--device", default="mps")
    parser.add_argument(
        "--subset",
        type=Path,
        help="Warm up COCO-80 on a JSON mapping from train2017 filenames to SHA-256",
    )
    parser.add_argument("--plan", choices=tuple(PLANS), required=True)
    parser.add_argument("--compact", action="store_true", default=argparse.SUPPRESS)
    parser.add_argument("--bf16", action="store_true", default=argparse.SUPPRESS)
    parser.add_argument("--rank-mix", type=float, default=argparse.SUPPRESS)
    parser.add_argument(
        "--finish",
        type=int,
        default=argparse.SUPPRESS,
        help="Last COCO updates with full views and limited augmentation",
    )
    parser.add_argument(
        "--wide",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Add a stride-32 head when starting from three-level R50 weights",
    )
    parser.add_argument(
        "--coco-crops",
        choices=("visible", "paired"),
        default=argparse.SUPPRESS,
        help="Clip targets to visible pixels, optionally keeping half of each batch uncropped",
    )
    parser.add_argument("--lr", type=float, default=0.00024)
    for key, default in {
        "seed": 42,
        "workers": 3,
        "steps": 2500,
        "side": 384,
        "save": 500,
    }.items():
        parser.add_argument("--" + key, type=int, default=default)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="COCO-80 only, load available training images for a short technical check",
    )
    parser.add_argument("--resume", action="store_true")
    train(parser.parse_args())
