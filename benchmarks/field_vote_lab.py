"""Fit and test the single-pass proposal correction branch on a checked VV Field cache."""

import argparse
import json
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

from volokitin_vision import load_model
from volokitin_vision.detectors.field import decode
from volokitin_vision.detectors.field.net import digest
from volokitin_vision.export import write_json

from .field32_bootstrap import VAL_SHA, require
from .field32_coco import score
from .field51 import coco_rows, read_cache
from .field_vote import WIDTH, VoteHead, inputs, labels, objective, variants

FORMAT = "vv-field-vote/2"
ARMS = ("scores", "geometry", "joint")


def records(manifest, cache):
    for (key, w, h, count), raw in zip(manifest["images"], cache, strict=True):
        yield key, (w, h), raw[:count]


def examples(manifest, cache, data):
    ids = tuple(c[0] for c in manifest["categories"])
    keys = {row[0] for row in manifest["images"]}
    annotations = defaultdict(list)
    for a in data["annotations"]:
        if a["image_id"] in keys:
            annotations[a["image_id"]].append(a)
    for index, (key, size, raw) in enumerate(records(manifest, cache)):
        ref, x = inputs(raw, size)
        d = ref
        y = labels(d, annotations[key], ids)
        yield np.column_stack((x, d[:, 4], d[:, 5] * d[:, 6], y))
        if (index + 1) % 1024 == 0:
            print("Train features", index + 1, flush=True)


def fit(args):
    manifest, cache, data = read_cache(args.root, args.cache, "train2017")
    args.output.mkdir(parents=True, exist_ok=False)
    batch = torch.from_numpy(np.concatenate(list(examples(manifest, cache, data))))
    del data
    require(
        len(batch) > 0
        and torch.isfinite(batch).all().item()
        and (batch[:, -6] > 0).any().item(),
        "Invalid samples",
    )
    torch.manual_seed(args.seed)
    head = VoteHead()
    opt = torch.optim.AdamW(head.parameters(), lr=0.003)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, args.epochs, eta_min=0.00015
    )
    losses = []
    for epoch in range(args.epochs):
        total = 0.0
        for idx in torch.randperm(len(batch)).split(4096):
            rows = batch[idx]
            opt.zero_grad(set_to_none=True)
            out = head(rows[:, :WIDTH], rows[:, WIDTH].long())
            cost = objective(out, rows[:, WIDTH + 1], rows[:, WIDTH + 2 :])
            cost.backward()
            torch.nn.utils.clip_grad_norm_(
                head.parameters(), 5.0, error_if_nonfinite=True
            )
            opt.step()
            total += cost.item() * len(rows)
        sched.step()
        losses.append(total / len(batch))
        print("Epoch", epoch + 1, losses[-1], flush=True)
    stats = {
        "format": FORMAT,
        "parent_sha256": manifest["checkpoint_sha256"],
        "recipe": manifest["recipe"],
        "train_manifest_sha256": digest(args.cache / "train2017/manifest.json"),
        "seed": args.seed,
        "train_images": len(manifest["images"]),
        "samples": len(batch),
        "losses": losses,
        "positive": int((batch[:, -6] > 0).sum()),
        "parameters": manifest["parameters"]
        + sum(p.numel() for p in head.parameters()),
    }
    file = args.output / "head.pt"
    with file.open("xb") as f:
        torch.save({**stats, "state": head.state_dict()}, f)
    write_json(args.output / "fit.json", {**stats, "sha256": digest(file)})


def restore(file, parent, recipe):
    r = torch.load(file, map_location="cpu", weights_only=True)
    require(
        r["format"] == FORMAT
        and r["parent_sha256"] == parent
        and r["recipe"] == recipe,
        "Head incompatible with parent",
    )
    head = VoteHead()
    head.load_state_dict(r["state"], strict=True)
    require(
        all(torch.isfinite(p).all().item() for p in head.parameters()), "Nonfinite head"
    )
    return head.eval()


def detect(head, raw, size, recipe):
    return {
        name: decode.combine([v], size, recipe)[:100]
        for name, v in variants(head, raw, size).items()
    }


def evaluate(args):
    m, cache, data = read_cache(args.root, args.cache, "val2017")
    head = restore(args.head, m["checkpoint_sha256"], m["recipe"])
    predictions = (
        (key, detect(head, raw, size, m["recipe"]))
        for key, size, raw in records(m, cache)
    )
    score_arms(args, head, m, data, predictions)


def score_arms(args, head, m, data, predictions):
    from pycocotools.coco import COCO

    index = -1
    ids = [row[0] for row in m["categories"]]
    args.output.mkdir(parents=True, exist_ok=False)
    with ExitStack() as stack:
        files = {}
        for arm in ARMS:
            dest = args.output / arm
            dest.mkdir()
            files[arm] = stack.enter_context((dest / "predictions.jsonl").open("x"))
        for index, (key, detections) in enumerate(predictions):
            require(
                key == m["images"][index][0] and set(detections) == set(ARMS),
                "Unexpected frame or evaluation arm",
            )
            for name, d in detections.items():
                print(
                    json.dumps(
                        {"id": key, "rows": coco_rows(key, d, ids)}, allow_nan=False
                    ),
                    file=files[name],
                )
            if (index + 1) % 500 == 0:
                print("Validation", index + 1, flush=True)
    require(index + 1 == len(m["images"]) == 5000, "Missing COCO frames")
    gt = COCO()
    gt.dataset = data
    gt.createIndex()
    for arm in ARMS:
        folder = args.output / arm
        stream = folder / "predictions.jsonl"
        with stream.open() as f:
            rows = [r for line in f for r in json.loads(line)["rows"]]
        breakdown = []
        metrics = score(gt, rows, category=None, breakdown=breakdown)
        del rows
        write_json(
            folder / "report.json",
            {
                "category": "COCO-80",
                "maxDets": 100,
                "frames": len(data["images"]),
                "device": m["device"],
                "val_manifest_sha256": digest(args.cache / "val2017/manifest.json"),
                "selection": arm,
                "recipe": m["recipe"],
                "labels_sha256": VAL_SHA,
                "predictions_sha256": digest(stream),
                "checkpoint_sha256": digest(args.head),
                "parent_sha256": m["checkpoint_sha256"],
                "metrics": metrics,
                "by_category": breakdown,
                "parameters": m["parameters"]
                + sum(p.numel() for p in head.parameters()),
            },
        )
        print(arm, metrics, flush=True)


def predict(args):
    from PIL import Image

    model = load_model("field", checkpoint=args.checkpoint, device=args.device)
    a = model.adapter
    head = restore(args.head, a.weights_sha256, a.recipe)
    with Image.open(args.image) as image:
        rgb = image.convert("RGB")
    if max(rgb.size) > 640:
        raise ValueError("This probe is for a single COCO-sized image")
    d = detect(head, decode.proposals(a.net, rgb), rgb.size, a.recipe)[args.arm]
    print(
        json.dumps(
            coco_rows(args.image_id, d, [c.category_id for c in model.categories]),
            allow_nan=False,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(required=True)
    for fn in (fit, evaluate, predict):
        cmd = subs.add_parser(fn.__name__)
        cmd.set_defaults(fn=fn)
        if fn != predict:
            for name in ("root", "cache", "output"):
                cmd.add_argument("--" + name, type=Path, required=True)
        if fn != fit:
            cmd.add_argument("--head", type=Path, required=True)
        if fn == fit:
            cmd.add_argument("--seed", type=int, default=5101)
            cmd.add_argument("--epochs", type=int, default=8)
        if fn == predict:
            cmd.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
            cmd.add_argument("--checkpoint", type=Path, required=True)
            cmd.add_argument("--image", type=Path, required=True)
            cmd.add_argument("--image-id", type=int, default=1)
            cmd.add_argument("--arm", choices=ARMS, default="joint")
    args = parser.parse_args()
    torch.set_num_threads(2 if args.fn == fit else 1)
    if getattr(args, "epochs", 1) < 1:
        parser.error("Expected positive epoch count")
    args.fn(args)


if __name__ == "__main__":
    main()
