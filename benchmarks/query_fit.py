"""Fit the VV Query head on fixed D-FINE-S feature tensors. Training split only."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from tools.night09 import encode, sha
from volokitin_vision.export import write_json

from . import query_source as source
from .field32_bootstrap import require
from .field_dev import _score, prepare
from .query_head import KINDS, WIDTH, QueryHead, objective
from .query_truth import supervision

FORMAT = "vv-query-head/1"


def cache(folder, part, side, ids=None):
    sub = folder / f"{part}-{side}"
    m = json.loads((sub / "manifest.json").read_bytes())
    require(
        m["origin"] == source.WEIGHTS
        and m["side"] == side
        and m["part"] == part
        and m["labels"] == source.split.TRAIN_SHA256
        and m["id_digest"] == hashlib.sha256(encode(m["ids"])).hexdigest()
        and (ids is None or m["ids"] == list(ids)),
        "Unexpected query feature provenance",
    )
    path = sub / "queries.npy"
    require(sha(path) == m["sha256"], "Modified features")
    x = np.load(path, mmap_mode="c", allow_pickle=False)
    require(
        x.dtype == np.float32
        and (m["queries"] == 300 or (part == "train" and m["queries"] == 100))
        and x.shape == (len(m["ids"]), m["queries"], source.WIDTH),
        "Wrong feature shape",
    )
    return m, torch.from_numpy(x)


def semantic(origin):
    from safetensors.torch import load_file

    file = origin / "model.safetensors"
    require(sha(file) == source.WEIGHTS, "Unexpected transfer checkpoint")
    weights = load_file(file)
    return {
        k: weights[f"model.decoder.class_embed.2.{k}"].clone()
        for k in ("weight", "bias")
    }


def targets(data, ids, rows):
    keys = set(ids)
    images = {o["id"]: (o["width"], o["height"]) for o in data["images"]}
    labels = defaultdict(list)
    for ann in data["annotations"]:
        if ann["image_id"] in keys:
            labels[ann["image_id"]].append(ann)
    result = torch.empty((len(ids), rows.shape[1], 85), dtype=torch.float32)
    dest = result.numpy()
    for i, (k, x) in enumerate(zip(ids, rows.numpy(), strict=True)):
        # A few background queries have reversed corners. Make those boxes
        # empty, as in prediction filtering, without moving valid proposals.
        boxes = x[:, -84:-80].copy()
        boxes[:, 2:] = boxes[:, 2:].clip(min=0)
        y, b = supervision(boxes, x[:, -80:], labels[k], images[k], source.IDS)
        dest[i, :, :80] = y
        dest[i, :, 80:] = b
    return result


@torch.no_grad()
def feature_set(head, x):
    # The semantic projection is fixed during these runs.
    destination = torch.empty((len(x), x.shape[1], 80 + WIDTH))
    position = 0
    for group in x.split(64):
        logits, context = head.inputs(*source.parts(group)[:-1])
        block = torch.cat([logits, context], -1)
        destination[position : position + len(group)] = block
        position += len(group)
    require(
        all(torch.isfinite(q).all() for q in destination.split(64)),
        "Nonfinite features",
    )
    return destination


def restore(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    require(
        saved["format"] == FORMAT and saved["origin"] == source.WEIGHTS,
        "Foreign query head",
    )
    net = QueryHead(saved["kind"])
    net.load_state_dict(saved["state"], strict=True)
    require(
        all(torch.isfinite(p).all() for p in net.parameters()), "Nonfinite query head"
    )
    return net.eval(), saved


def train(kind, record, sem, features, x, y, epochs, output):
    torch.manual_seed(source.SEED)
    gen = torch.Generator().manual_seed(source.SEED)
    head = QueryHead(kind)
    head.semantic.load_state_dict(sem)
    params = [p for p in head.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=0.002, weight_decay=0.025)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, epochs, eta_min=0.00012
    )
    loss = []
    for epoch in range(epochs):
        total = 0.0
        for ids in torch.randperm(len(x), generator=gen).split(48):
            current, prev, _, _, boxes, prior = source.parts(x[ids])
            gt = y[ids]
            f = features[ids]
            optimizer.zero_grad(set_to_none=True)
            out = head.predict(current, prev, boxes, f[..., :80], f[..., 80:])
            cost = objective(
                *out, gt[..., :80], gt[..., 80:], prior, full=record["queries"] == 300
            )
            cost.backward()
            torch.nn.utils.clip_grad_norm_(params, 3.0, error_if_nonfinite=True)
            optimizer.step()
            total += cost.item() * len(ids)
        schedule.step()
        loss.append(total / len(x))
        print(kind, epoch + 1, loss[-1], flush=True)
    saved = {
        "format": FORMAT,
        "origin": source.WEIGHTS,
        "side": record["side"],
        "kind": kind,
        "head_parameters": sum(p.numel() for p in head.parameters()),
        "trainable": sum(p.numel() for p in params),
        "loss": loss,
        "seed": source.SEED,
        "training_images": len(x),
        "queries_per_image": record["queries"],
        "image_sha": record["id_digest"],
        "cache_sha": record["sha256"],
    }
    file = output / f"{kind}.pt"
    with file.open("xb") as f:
        torch.save({**saved, "state": head.eval().state_dict()}, f)
    write_json(output / f"{kind}.json", {**saved, "sha256": sha(file)})
    return file


@torch.inference_mode()
def score(ds, head, features, mode, folder):
    rows = []
    cursor = 0
    folder.mkdir(parents=True, exist_ok=False)
    stream = folder / "predictions.jsonl"
    with stream.open("x") as f:
        for batch in features.split(16):
            parts = source.parts(batch)
            if head is None:
                scores, boxes = parts[-1], parts[-2]
            else:
                scores, boxes = head(*parts[:-1])
            for s, b in zip(scores, boxes, strict=True):
                key = ds.ids[cursor]
                image = ds.gt.imgs[key]
                result = source.detections(key, (image["width"], image["height"]), s, b)
                print(json.dumps({"id": key, "rows": result}, allow_nan=False), file=f)
                rows.extend(result)
                cursor += 1
    require(cursor == len(ds.ids), "Incomplete dev prediction")
    metrics, per_class = _score(ds.gt, rows)
    report = {
        "split": ds.split,
        "mode": mode,
        "frames": cursor,
        "metrics": metrics,
        "by_category": per_class,
        "predictions_sha256": sha(stream),
    }
    write_json(folder / "report.json", report)
    print(ds.split, mode, metrics, flush=True)
    return metrics


def fit(args):
    m, x = cache(args.cache, "train", args.side)
    data = source.training_data(args.root)
    ids = source.sample(data, "train", len(x))
    require(ids == m["ids"], "Changed training image selection")
    require(args.epochs > 0, "Expected positive epoch count")
    args.output.mkdir(parents=True, exist_ok=False)
    print("assign", len(ids), flush=True)
    y = targets(data, ids, x)
    del data
    print("positive", int((y[..., :80] > 0).sum()), flush=True)
    weight = semantic(args.origin)
    prep = QueryHead("margins")
    prep.semantic.load_state_dict(weight)
    f = feature_set(prep, x)
    learned = {}
    for kind in KINDS:
        learned[kind] = train(kind, m, weight, f, x, y, args.epochs, args.output)
    del x, f, y
    ds = prepare(args.root)
    dev, features = cache(args.cache, "dev", args.side, ds.ids)
    scores = {}
    for kind, file in learned.items():
        head, _saved = restore(file)
        scores[kind] = score(ds, head, features, kind, args.output / "dev" / kind)["AP"]
    primary = min(scores, key=lambda k: (-scores[k], k))
    write_json(
        args.output / "choice.json",
        {
            "side": args.side,
            "scores": scores,
            "primary": primary,
            "sha256": sha(learned[primary]),
            "dev_control": dev["metrics"]["AP"],
            "origin": source.WEIGHTS,
        },
    )


def confirm(args):
    choice = json.loads((args.output / "choice.json").read_bytes())
    primary = min(KINDS, key=lambda k: (-choice["scores"][k], k))
    require(
        primary == choice["primary"]
        and choice["origin"] == source.WEIGHTS
        and choice["scores"][primary] > choice["dev_control"],
        "No eligible development winner",
    )
    file = args.output / (choice["primary"] + ".pt")
    require(
        sha(file) == choice["sha256"] and choice["side"] == args.side,
        "Selection changed",
    )
    ds = prepare(args.root, "reserve")
    m, x = cache(args.cache, "reserve", args.side, ds.ids)
    head, saved = restore(file)
    require(
        saved["side"] == args.side and saved["kind"] == choice["primary"],
        "Different query candidate",
    )
    out = args.output / "reserve"
    baseline = score(ds, None, x, "control", out / "control")
    require(baseline == m["metrics"], "Control changed")
    metrics = score(ds, head, x, saved["kind"], out / saved["kind"])
    write_json(
        out / "result.json",
        {
            **choice,
            "control": baseline,
            "candidate": metrics,
            "gain": metrics["AP"] - baseline["AP"],
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fit", "confirm"))
    for name in ("root", "output", "cache", "origin"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--side", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=6)
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.action == "fit":
        fit(args)
    else:
        confirm(args)


if __name__ == "__main__":
    main()
