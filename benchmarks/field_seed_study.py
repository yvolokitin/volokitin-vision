"""COCO train2017 screening of a small-object ranking residual before top-800."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from tools.fieldnext_split import DEMO_IDS, TRAIN_SHA256, holdout_ids
from tools.night09 import encode, sha
from volokitin_vision.detectors.field import decode
from volokitin_vision.export import write_json

from . import field_decoder as architecture
from . import field_decoder_bundle as bundle
from . import field_decoder_data as data
from . import field_decoder_score as score
from . import field_seed as seed
from .field32_bootstrap import require
from .field_decoder_study import PARENT
from .field_seed_targets import targets

PLAN = "abb1ed991a5d56435bb34271c79b193952c5342fe625b09d3ccde18f246fdc00"
EDGE = "b5b9b2d8ed6232fbd095e5b0c3546e9868080a7dab174d63c89c3e7fa82a3bb4"


def selection(dataset):
    held = set(holdout_ids(dataset)) | DEMO_IDS | set(data.selection(dataset, "train"))
    return random.Random(6153).sample(
        sorted(x["id"] for x in dataset["images"] if x["id"] not in held), 8192
    )


def frames(root):
    path = root / "annotations/instances_train2017.json"
    require(sha(path) == TRAIN_SHA256, "COCO train2017 labels required")

    def compact(row):
        row.pop("segmentation", None)
        return row

    with path.open() as stream:
        ds = json.load(stream, object_hook=compact)
    selected = selection(ds)
    anns = {k: [] for k in selected}
    for ann in ds["annotations"]:
        if ann["image_id"] in anns:
            anns[ann["image_id"]].append(ann)
    sizes = {r["id"]: (r["width"], r["height"]) for r in ds["images"]}
    return [(k, *sizes[k]) for k in selected], anns


@torch.inference_mode()
def collect(args):
    dst = args.work / "cache"
    dst.mkdir()
    info, anns = frames(args.root)
    parent = data.adapter_for(args.parent, args.device)
    classes = [cid for cid, _ in data.VOCAB]
    require(parent.weights_sha256 == PARENT, "Expected original Wide-Rank")
    net = parent.net
    buf = np.lib.format.open_memmap(
        dst / "cells.npy", "w+", np.float16, (len(info), seed.LIMIT, seed.WIDTH + 1)
    )
    start = time.monotonic()
    for i, keys, items in data.batches(args.train, info, 8):
        scaled, rgb = zip(*items, strict=True)
        p2 = net.features(
            torch.from_numpy(np.stack(rgb)).to(parent.device).permute(0, 3, 1, 2)
        )[0]
        pred = net.heads[0](p2)
        boxes, features = seed.extract(p2, pred, scaled)
        if i == 0:
            control = decode.decode(pred, scaled, 640, 0, 4, 24, seed.LIMIT)
            torch.testing.assert_close(boxes.cpu(), control.cpu(), rtol=0, atol=0)
        rows = boxes.cpu().numpy()
        buf[i : i + len(keys), :, :-1] = features.cpu().numpy()
        for j, (k, w, h) in enumerate(keys):
            buf[i + j, :, -1] = targets(rows[j], anns[k], classes, (w, h), scaled[j])
        if i == 0 or (i + len(keys)) % 256 == 0:
            print("collect", i + len(keys), time.monotonic() - start, flush=True)
    buf.flush()
    del buf
    write_json(
        dst / "manifest.json",
        {
            "plan": PLAN,
            "cells": sha(dst / "cells.npy"),
            "ids": hashlib.sha256(encode(info)).hexdigest(),
            "parent": PARENT,
        },
    )


def train(args):
    dst = args.work / "cache"
    meta = json.loads((dst / "manifest.json").read_bytes())
    require(
        meta["cells"] == sha(dst / "cells.npy")
        and meta["parent"] == PARENT
        and meta["plan"] == PLAN,
        "Changed P2 cache",
    )
    buf = np.load(dst / "cells.npy", mmap_mode="c", allow_pickle=False)
    require(
        buf.shape == (8192, seed.LIMIT, seed.WIDTH + 1) and buf.dtype == np.float16,
        "Invalid cell data",
    )
    cells = torch.from_numpy(buf)
    print("positive", int((cells[:, :, -1] > 0).sum()), flush=True)
    torch.manual_seed(6154)
    gen = torch.Generator().manual_seed(6154)
    head = seed.Rank().to(args.device)
    opt = torch.optim.AdamW(head.parameters(), lr=0.002, weight_decay=0.025)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 6, eta_min=0.00012)
    cells = cells.to(args.device)
    history = []
    start = time.monotonic()
    for epoch in range(6):
        losses = []
        for idx in torch.randperm(len(cells), generator=gen).split(32):
            batch = cells.index_select(0, idx.to(args.device)).reshape(
                -1, seed.WIDTH + 1
            )
            y = batch[:, -1].float()
            opt.zero_grad(set_to_none=True)
            change = head(batch[:, :-1])
            # Learn class confidence at the original location. The existing
            # quality factor continues to penalize poor localization.
            joint = (batch[:, 53].float() + change).sigmoid() * batch[
                :, 52
            ].float().sigmoid()
            loss = F.binary_cross_entropy(
                joint.clamp(1e-7, 1 - 1e-7), y.clamp(0, 1), reduction="none"
            )
            cost = (loss * (y >= 0)).sum() / (y >= 0).sum().clamp_min(1)
            cost.backward()
            torch.nn.utils.clip_grad_norm_(
                head.parameters(), 3.0, error_if_nonfinite=True
            )
            opt.step()
            losses.append(cost.detach())
        sched.step()
        history.append(torch.stack(losses).mean().item())
        print(epoch + 1, history[-1], time.monotonic() - start, flush=True)
    head.eval().cpu()
    state = {
        "plan": PLAN,
        "seed": 6154,
        "history": history,
        "training": meta,
        "parent": PARENT,
        "params": architecture.count(head),
    }
    with (args.work / "rank.pt").open("xb") as file:
        torch.save({**state, "state": head.state_dict()}, file)
    write_json(args.work / "rank.json", {**state, "sha256": sha(args.work / "rank.pt")})


def decode_views(model, raw, maps, sizes, scaled):
    records = np.zeros((len(raw), data.KEPT, data.WIDTH + 6), np.float32)
    coords = np.zeros((len(raw), data.KEPT, 4), np.float32)
    for i, (r, size, shape) in enumerate(zip(raw, sizes, scaled, strict=True)):
        boxes, features = data.seed_rows(r, size, shape, model.parent.recipe)
        records[i, : len(boxes)] = np.column_stack((boxes, features))
        coords[i, : len(boxes)] = boxes[:, :4] * np.tile(np.asarray(shape) / size, 2)
    samples = (
        data.sample_maps(maps, torch.from_numpy(coords).to(model.parent.device))
        .half()
        .cpu()
    )
    q = torch.from_numpy(records)
    return architecture.results(q, model.head(q, samples), sizes, model.mode)


@torch.inference_mode()
def measure(args, part, blends):
    from .field_decoder_fit import restore_state

    require(sha(args.checkpoint) == EDGE, "Wrong Edge archive")
    model = bundle.load(args.checkpoint, args.device)
    weight = args.work / "rank.pt"
    meta = json.loads((args.work / "rank.json").read_bytes())
    require(meta["sha256"] == sha(weight) and meta["plan"] == PLAN, "Changed P2 rank")
    record = torch.load(weight, map_location="cpu", weights_only=True)
    head = restore_state(seed.Rank(), record.pop("state"))
    require(meta == {**record, "sha256": sha(weight)}, "Different P2 rank")
    require(
        model.params + architecture.count(head) <= 10_000_000, "Model exceeds budget"
    )
    net = model.parent.net
    frames = data.records(args.root, part)
    streams = {a: [] for a in blends}
    for i, keys, items in data.batches(args.train, frames, 8):
        sizes = [(w, h) for _, w, h in keys]
        scaled, rgb = zip(*items, strict=True)
        maps = net.features(
            torch.from_numpy(np.stack(rgb)).to(model.parent.device).permute(0, 3, 1, 2)
        )
        pred = [h(p) for h, p in zip(net.heads, maps, strict=True)]
        p2, x = seed.extract(maps[0], pred[0], scaled)
        p2, x = p2.cpu(), x.cpu()
        change = head(x)
        other = torch.cat(
            [
                decode.decode(z, scaled, 640, 0, s, 6 * s, 800)
                for z, s in zip(pred[1:], net.steps[1:], strict=True)
            ],
            1,
        ).cpu()
        for a in blends:
            if a == 0:
                raw = data.candidates(pred, scaled, net.steps).cpu().numpy()
            else:
                joined = torch.cat([seed.apply_rank(p2, x, change, a), other], 1)
                ids = joined[:, :, 7].topk(800).indices
                raw = joined.gather(1, ids[:, :, None].expand(-1, -1, 8)).numpy()
            boxes = decode_views(model, raw, maps, sizes, scaled)
            streams[a].extend((k, d) for (k, _, _), d in zip(keys, boxes, strict=True))
        if (i + len(keys)) % 128 == 0:
            print(part, i + len(keys), flush=True)
    metrics = {}
    for a in blends:
        r = score.evaluate(
            args.root,
            part,
            streams[a],
            args.work / part / str(a),
            {
                "blend": a,
                "plan_sha256": PLAN,
                "parent_sha256": EDGE,
                "checkpoint_sha256": sha(weight) if a else EDGE,
                "parameters": model.params + (architecture.count(head) if a else 0),
                "device": args.device,
            },
        )
        metrics[a] = r["metrics"]
        print(part, a, metrics[a], flush=True)
    selected = [
        a for a in blends if a and metrics[a]["AP_S"] >= metrics[0]["AP_S"] + 0.20
    ]
    winner = min(selected, key=lambda a: (-metrics[a]["AP"], a)) if selected else None
    gate = winner is not None and metrics[winner]["AP"] > metrics[0]["AP"]
    write_json(
        args.work / (part + ".json"),
        {
            "plan": PLAN,
            "winner": winner,
            "eligible": gate,
            "metrics": {str(k): v for k, v in metrics.items()},
            "weights": sha(weight),
        },
    )
    return winner, gate


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("collect", "train", "measure"))
    for name in ("work", "root", "train", "parent", "checkpoint"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="mps")
    opts = parser.parse_args()
    require(
        sha(opts.work / "plan.txt") == PLAN and sha(opts.parent) == PARENT,
        "Expected registered plan and parent",
    )
    torch.set_num_threads(3)
    if opts.action == "collect":
        collect(opts)
    elif opts.action == "train":
        train(opts)
    else:
        selected, advance = measure(opts, "dev", (0, *seed.BLENDS))
        if advance:
            selected, advance = measure(opts, "reserve", (0, selected))
        print("selected", selected, "eligible", advance)
