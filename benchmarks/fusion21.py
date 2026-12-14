"""Cross-view box refinement on frozen detector outputs. See pilot21.md."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision.ops import batched_nms, box_iou

from . import data17, vismetric17
from .transfer09 import sha
from .vision17 import write


SEEDS = (42, 17, 91)
MODES = ("whole", "tiles", "nms", "single", "cross")


def windows(width, height):
    w, h = math.ceil(width*9/16), math.ceil(height*9/16)
    return [(0, 0, width, height)] + [(x, y, x+w, y+h)
                                     for y in (0, height-h) for x in (0, width-w)]


def proposals(adapter, image):
    """The adapter returns zero-based labels, xyxy boxes and confidences."""
    views = windows(*image.size)
    crops = [image] + [image.crop(b) for b in views[1:]]
    items = []
    for i, (view, (ids, xyxy, scores)) in enumerate(zip(views, adapter.raw(crops), strict=True)):
        if len(ids) != 300:
            raise ValueError("Expected 300 outputs per view")
        left, top = view[:2]
        boxes = np.asarray(xyxy, np.float64) + [left, top, left, top]
        items.append(np.column_stack((boxes, scores, ids, np.full(len(ids), i))))
    rows = np.concatenate(items)
    validate(rows)
    return rows


def validate(rows):
    if (rows.shape != (1500, 7) or not np.isfinite(rows).all()
            or not np.isin(rows[:, 5], np.arange(10)).all()
            or not np.array_equal(rows[:, 6], np.arange(5).repeat(300))
            or not np.all((0 <= rows[:, 4]) & (rows[:, 4] <= 1))):
        raise ValueError("Invalid candidate geometry, score, label or view")


def extract(adapter, frames, output):
    output.mkdir(parents=True, exist_ok=False)
    with Image.open(frames[0].path) as source:
        proposals(adapter, source.convert("RGB"))
    manifest = {}
    for i, frame in enumerate(frames):
        with Image.open(frame.path) as source:
            image = source.convert("RGB")
        adapter.synchronize()
        start = time.perf_counter()
        rows = proposals(adapter, image)
        adapter.synchronize()
        seconds = time.perf_counter()-start
        out = output/(frame.name+".npy")
        np.save(out, rows, allow_pickle=False)
        invalid = int((rows[:, 2:4] <= rows[:, :2]).any(axis=1).sum())
        manifest[frame.name] = dict(size=image.size, image=sha(frame.path), degenerate=invalid,
                                    seconds=seconds, detections=sha(out))
        if i % 50 == 0:
            print(i, len(frames), flush=True)
    write(output/"manifest.json", dict(images=manifest, version=adapter.version, model=adapter.backend,
                                      weights=adapter.weights_sha256, device=adapter.device))
def read(folder, frames):
    manifest = json.loads((folder/"manifest.json").read_bytes())
    if list(manifest["images"]) != [r.name for r in frames]:
        raise ValueError("Unexpected frame list")
    for frame in frames:
        rec = manifest["images"][frame.name]
        source = folder/(frame.name+".npy")
        if rec["detections"] != sha(source) or rec["image"] != sha(frame.path):
            raise ValueError("Candidates or source changed")
        with Image.open(frame.path) as im:
            if list(im.size) != rec["size"]:
                raise ValueError("Wrong size")
        rows = np.load(source, allow_pickle=False)
        validate(rows)
        valid = (rows[:, 2:4] > rows[:, :2]).all(1)
        if int((~valid).sum()) != rec["degenerate"]:
            raise ValueError("Unexpected empty box count")
        yield frame, tuple(rec["size"]), rows[valid]


def encode(rows, size):
    """One same-class neighbour from another scale or a displaced view.

    Match by IoU only, discount spatially incompatible votes. Missing
    neighbours contribute zero. Pass zeros for all votes in the control.
    """
    t = torch.as_tensor(rows, dtype=torch.float32)
    boxes, score = t[:, :4], t[:, 4:5]
    ids, views = t[:, 5].long(), t[:, 6].long()
    rects = torch.tensor(windows(*size), dtype=torch.float32)[views]
    dims = (boxes[:, 2:]-boxes[:, :2]).clamp(min=.1)
    scale = rects[:, 2:]-rects[:, :2]
    dist = torch.cat((boxes[:, :2]-rects[:, :2], rects[:, 2:]-boxes[:, 2:]), dim=1)
    interior = torch.cat((rects[:, :2] != 0, rects[:, 2:] != torch.tensor(size)), dim=1)
    edges = torch.exp(-4*(dist/dims.repeat(1, 2)).clamp(0, 4))
    feature = torch.cat([torch.logit(score, eps=1e-5), (views == 0).float()[:, None],
                         torch.log(dims/scale), edges, edges*interior,
                         nn.functional.one_hot(ids, 10).float()], dim=1)
    vote = t.new_zeros((len(t), 8))
    for c in ids.unique():
        idx = torch.where(ids == c)[0]
        same = views[idx, None] == views[idx][None]
        match = box_iou(boxes[idx], boxes[idx]).masked_fill_(same, 0)
        overlap, closest = torch.nan_to_num(match).max(1)
        other = idx[closest]
        offset = (boxes[other]-boxes[idx])/dims[idx].repeat(1, 2)
        vote[idx] = torch.cat((overlap[:, None], score[other], (views[other] == 0).float()[:, None],
                               offset.clamp(-2, 2), (overlap*score[other, 0])[:, None]), 1)
        vote[idx[overlap < .15]] = 0
    return feature, vote


def supervision(frame, size, rows):
    """Quality and edge residuals from train annotations, with ignored areas masked."""
    gt = vismetric17._rows(frame.rows, True)
    dt = np.zeros((len(rows), 8))
    dt[:, :4] = rows[:, :4]
    dt[:, 2:4] -= dt[:, :2]
    dt[:, 5], dt[:, 7] = rows[:, 5]+1, np.arange(len(dt))
    gt, kept = vismetric17._filter(gt, dt, size)
    valid = np.zeros(len(rows), dtype=bool)
    valid[kept[:, 7].astype(int)] = True
    b = torch.tensor(rows[:, :4], dtype=torch.float32)
    target = torch.zeros(len(b), 6)
    for c in range(1, 11):
        j = np.flatnonzero(dt[:, 5] == c)
        if not len(j):
            continue
        ignored = gt[(gt[:, 5] == 11) | ((gt[:, 5] == c) & (gt[:, 4] == 0))]
        area = dt[j, 2:4].prod(1)
        for x, y, w, h in ignored[:, :4]:
            inter = np.minimum(rows[j, 2:4], [x+w, y+h]) - np.maximum(rows[j, :2], [x, y])
            valid[j[np.maximum(inter, 0).prod(1)*2 >= area]] = False
        lab = gt[(gt[:, 5] == c) & (gt[:, 4] == 1) & (gt[:, 2:4] > 0).all(1)]
        if len(lab):
            rect = torch.tensor(lab[:, :4], dtype=torch.float32)
            rect[:, 2:] += rect[:, :2]
            overlap, idx = box_iou(b[j], rect).max(1)
            target[j, 0] = (overlap[:, None] >= torch.tensor(vismetric17.THRESHOLDS)).float().mean(1)
            target[j, 1] = (overlap >= .50).float()
            dims = (b[j, 2:]-b[j, :2]).clamp(min=.1)
            target[j, 2:] = ((rect[idx]-b[j])/dims.repeat(1, 2)).clamp(-.4, .4)
    return torch.as_tensor(valid), target


class Fusion(nn.Module):
    """Predict IoU quality and per-edge corrections around the source box."""

    def __init__(self, cross):
        super().__init__()
        self.cross = cross
        self.head = nn.Sequential(nn.Linear(30, 64), nn.SiLU(), nn.Linear(64, 32),
                                  nn.SiLU(), nn.Linear(32, 5))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, feature, vote):
        x = torch.cat((feature, vote if self.cross else torch.zeros_like(vote)), dim=1)
        y = self.head(x)
        return y[:, 0]+feature[:, 0], .25*torch.tanh(y[:, 1:])


def training_data(folder, frames):
    items = []
    for frame, size, rows in read(folder, frames):
        rows = rows[rows[:, 4] > .005]
        keep, target = supervision(frame, size, rows)
        feature, vote = encode(rows, size)
        items.append((feature[keep], vote[keep], target[keep]))
    return tuple(torch.cat(t) for t in zip(*items, strict=True))


def fit(data, cross, seed, steps=2000):
    torch.manual_seed(seed)
    model = Fusion(cross)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    feature, vote, targets = data
    positives = torch.where(targets[:, 1] > 0)[0]
    if not len(positives) or steps <= 0:
        raise ValueError("Empty training schedule or no positive rows")
    generator = torch.Generator().manual_seed(seed+5000)
    history, digest = [], hashlib.sha256()
    for i in range(steps):
        uniform = torch.randint(len(targets), (192,), generator=generator)
        extra = positives[torch.randint(len(positives), (64,), generator=generator)]
        indices = torch.cat((uniform, extra))
        digest.update(indices.numpy().tobytes())
        logits, residual = model(feature[indices], vote[indices])
        truth = targets[indices]
        quality = nn.functional.binary_cross_entropy_with_logits(logits, truth[:, 0])
        boxes = nn.functional.smooth_l1_loss(residual, truth[:, 2:], beta=.05, reduction="none")
        loss = quality + 3*(boxes.mean(1)*truth[:, 1]).sum()/truth[:, 1].sum()
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite training loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if i % 200 == 0 or i+1 == steps:
            history.append((i+1, loss.item()))
    return model, dict(cross=cross, seed=seed, steps=steps, candidates=len(targets),
                       hits=len(positives), history=history, batches_sha256=digest.hexdigest(),
                       parameters=sum(p.numel() for p in model.parameters()))


def train(root, folder, output):
    frames = data17.read_split(root, "train")[:256]
    if len(frames) != 256:
        raise ValueError("Missing training data")
    data = training_data(folder, frames)
    output.mkdir(parents=True, exist_ok=False)
    for seed in SEEDS:
        for mode in ("single", "cross"):
            model, stats = fit(data, mode == "cross", seed)
            dest = output/f"{mode}-{seed}.pt"
            torch.save(model.state_dict(), dest)
            stats.update(checkpoint=sha(dest), manifest=sha(folder/"manifest.json"),
                         annotations=hashlib.sha256(json.dumps([r.rows for r in frames]).encode()).hexdigest())
            write(dest.with_suffix(".json"), stats)
            print(dest, stats["history"][-1], flush=True)
def restore(dest, cross, seed):
    stats = json.loads(dest.with_suffix(".json").read_bytes())
    if (sha(dest) != stats["checkpoint"] or stats["cross"] != cross or stats["seed"] != seed
            or stats["steps"] != 2000):
        raise ValueError("Wrong checkpoint")
    model = Fusion(cross)
    model.load_state_dict(torch.load(dest, map_location="cpu", weights_only=True), strict=True)
    if any(not p.isfinite().all() for p in model.parameters()):
        raise ValueError("Nonfinite weights")
    return model.eval()


@torch.inference_mode()
def merge(rows, size, mode, model=None):
    if mode not in MODES or (model is not None) != (mode in ("single", "cross")):
        raise ValueError("Unexpected fusion mode")
    if mode == "whole":
        return rows[rows[:, 6] == 0]
    keep = rows[:, 4] > .005
    if mode == "tiles":
        keep &= rows[:, 6] != 0
    subset = rows[keep]
    if not len(subset):
        return subset
    if model is not None:
        if model.cross != (mode == "cross"):
            raise ValueError("Wrong refinement head")
        logits, offset = model(*encode(subset, size))
        dims = subset[:, 2:4]-subset[:, :2]
        subset[:, 4] = logits.sigmoid().numpy()
        subset[:, :4] += offset.numpy()*np.tile(dims, (1, 2))
    bounds = np.array(size*2)
    subset[:, :4] = subset[:, :4].clip(0, bounds)
    subset = subset[(subset[:, 2:4] > subset[:, :2]).all(1)]
    t = torch.from_numpy(subset)
    selected = batched_nms(t[:, :4], t[:, 4], t[:, 5].long(), .50)
    return subset[selected[:500].numpy()]


def detections(rows):
    dt = rows.copy()
    dt[:, 2:4] -= dt[:, :2]
    dt[:, 5] += 1
    dt[:, 6] = -1
    return np.column_stack((dt, -np.ones(len(rows)))).tolist()


def evaluate(root, folder, fits, output, mode, seed):
    frames = data17.read_split(root, "val")
    if len(frames) != 548:
        raise ValueError("Incomplete validation set")
    manifest = json.loads((folder/"val/manifest.json").read_bytes())
    model = checkpoint = None
    if mode in ("single", "cross"):
        path = fits/f"{mode}-{seed}.pt"
        model = restore(path, mode == "cross", seed)
        checkpoint = sha(path)
        spec = json.loads(path.with_suffix(".json").read_bytes())
        train = json.loads((folder/"train/manifest.json").read_bytes())
        if (spec["manifest"] != sha(folder/"train/manifest.json")
                or any(train[k] != manifest[k] for k in ("version", "model", "weights"))
                or {r["image"] for r in train["images"].values()} &
                   {r["image"] for r in manifest["images"].values()}):
            raise ValueError("Wrong decoder provenance or train/validation overlap")
    elif seed is not None:
        raise ValueError("Fixed baselines have no seed")
    output.mkdir(parents=True, exist_ok=False)
    sizes, predictions, latencies = {}, {}, []
    dest = output/"predictions.jsonl"
    with dest.open("x") as stream:
        for i, (frame, size, rows) in enumerate(read(folder/"val", frames)):
            if not i:
                merge(rows, size, mode, model)
            start = time.perf_counter()
            merged = merge(rows, size, mode, model)
            latencies.append((time.perf_counter()-start)*1000)
            sizes[frame.name] = size
            dt = detections(merged)
            predictions[frame.name] = dt
            print(json.dumps(dict(name=frame.name, rows=dt, size=size, ms=latencies[-1]),
                             separators=(",", ":"), allow_nan=False), file=stream)
    metrics = vismetric17.score({r.name: r.rows for r in frames}, predictions, image_sizes=sizes)
    report = dict(mode=mode, seed=seed, metrics=metrics, checkpoint=checkpoint, predictions=sha(dest),
                  manifest=sha(folder/"val/manifest.json"), merge_ms=float(np.median(latencies)),
                  p95_ms=float(np.percentile(latencies, 95)))
    write(output/"report.json", report)
    print(mode, seed, metrics["ap"], metrics["per_class"]["1"]["ap"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "evaluate"))
    for name in ("root", "folder", "fits"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.action == "train":
        train(args.root, args.folder/"train", args.fits)
    elif args.mode and args.output:
        evaluate(args.root, args.folder, args.fits, args.output, args.mode, args.seed)
    else:
        parser.error("Supply --mode and --output for evaluation")


if __name__ == "__main__":
    main()
