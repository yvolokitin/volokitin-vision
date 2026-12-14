"""Neural refinement of NMS winners using close matches in each other view."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torchvision.ops import box_iou

from . import data17, fusion21 as base, vismetric17
from .transfer09 import sha
from .vision17 import write


def sample(root):
    frames = data17.read_split(root, "train")
    if len(frames) != 6471:
        raise ValueError("Expected complete train")
    return sorted(frames[256:], key=lambda f: hashlib.sha256(("vv22:"+f.name).encode()).digest())[:1024]


def features(rows, size):
    anchors = base.merge(rows, size, "nms")
    candidates = rows[rows[:, 4] > .005].copy()
    candidates[:, :4] = np.clip(candidates[:, :4], 0, np.tile(size, 2))
    candidates = candidates[(candidates[:, 2:4] > candidates[:, :2]).all(1)]
    a = torch.tensor(anchors, dtype=torch.float32)
    b = torch.tensor(candidates, dtype=torch.float32)
    x, _ = base.encode(anchors, size)
    # Rows are aligned to the five fixed positions. Leave the own view out.
    votes = a.new_zeros((len(a), 5, 9))
    for c in a[:, 5].unique():
        idx = torch.where(a[:, 5] == c)[0]
        other = b[b[:, 5] == c]
        scores = torch.nan_to_num(box_iou(a[idx, :4], other[:, :4]))
        for view in range(5):
            valid = other[:, 6] == view
            if not valid.any():
                continue
            overlap, col = scores[:, valid].max(1)
            use = (overlap >= .3) & (a[idx, 6] != view)
            loc = idx[use]
            peer = other[valid][col[use]]
            dim = (a[loc, 2:4]-a[loc, :2]).clamp(min=.1)
            edge = (peer[:, :4]-a[loc, :4])/dim.repeat(1, 2)
            votes[loc, view, :4] = edge
            votes[loc, view, 4] = overlap[use]
            votes[loc, view, 5] = peer[:, 4]
            votes[loc, view, 6] = a[loc, 4]
            votes[loc, view, 7] = float(view == 0)
            votes[loc, view, 8] = (a[loc, 6] == 0).float()
    return anchors, x, votes


def weighted(x, votes):
    weights = votes[:, :, 5]*(votes[:, :, 4] >= .55)
    return (weights[:, :, None]*votes[:, :, :4]).sum(1)/(x[:, :1].sigmoid()+weights.sum(1, keepdim=True))


class VoteNet(nn.Module):
    """Learn a residual correction from an unordered set of relative edges."""

    def __init__(self, cross):
        super().__init__()
        self.cross = cross
        self.encode = nn.Sequential(nn.Linear(9, 24), nn.SiLU(), nn.Linear(24, 21))
        self.output = nn.Sequential(nn.Linear(43, 64), nn.SiLU(), nn.Linear(64, 32),
                                    nn.SiLU(), nn.Linear(32, 5))
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self, x, votes):
        if not self.cross:
            votes = torch.zeros_like(votes)
        active = (votes[:, :, 4:5] > 0).float()
        messages = self.encode(votes)
        # A separate trust coefficient per edge. A null vote keeps the original box.
        t = messages[:, :, :4].sigmoid()*active
        offset = (votes[:, :, :4]*t).sum(1)/(1+t.sum(1))
        z = (messages[:, :, 4:]*active).sum(1)/(1+active.sum(1))
        y = self.output(torch.cat((x, z, offset), dim=1))
        return y[:, 0], (offset+.125*y[:, 1:].tanh()).clamp(-.25, .25)


def fit(data, cross, seed, steps=3000):
    x, votes, target = data
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed+6000)
    model = VoteNet(cross)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    history, digest = [], hashlib.sha256()
    for i in range(steps):
        idx = torch.randint(len(target), (256,), generator=generator)
        digest.update(idx.numpy().tobytes())
        logits, residual = model(x[idx], votes[idx])
        truth = target[idx]
        quality = nn.functional.binary_cross_entropy_with_logits(logits+x[idx, 0], truth[:, 0])
        boxes = nn.functional.smooth_l1_loss(residual, truth[:, 2:], beta=.04, reduction="none")
        loss = quality + 3*(boxes.mean(1)*truth[:, 1]).sum()/truth[:, 1].sum().clamp(min=1)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite training loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if i % 200 == 0 or i+1 == steps:
            history.append((i+1, loss.item()))
    return model, dict(cross=cross, seed=seed, steps=steps, candidates=len(target),
                       history=history, batches_sha256=digest.hexdigest(),
                       parameters=sum(p.numel() for p in model.parameters()))


def train(root, train_folder, fits):
    items = []
    frames = sample(root)
    for frame, size, rows in base.read(train_folder, frames):
        a, x, votes = features(rows, size)
        keep, target = base.supervision(frame, size, a)
        items.append((x[keep], votes[keep], target[keep]))
    data = tuple(torch.cat(t) for t in zip(*items, strict=True))
    fits.mkdir(parents=True, exist_ok=False)
    for seed in base.SEEDS:
        for mode in ("single", "cross"):
            model, stats = fit(data, mode == "cross", seed)
            dest = fits/f"{mode}-{seed}.pt"
            torch.save(model.state_dict(), dest)
            stats.update(checkpoint=sha(dest), manifest=sha(train_folder/"manifest.json"),
                         annotations=hashlib.sha256(json.dumps([r.rows for r in frames]).encode()).hexdigest())
            write(dest.with_suffix(".json"), stats)
            print(dest, stats["history"][-1], flush=True)


def from_state(state, cross):
    with torch.random.fork_rng(devices=[]):
        model = VoteNet(cross).float()
    expected = model.state_dict()
    if not isinstance(state, dict) or set(state) != set(expected):
        raise ValueError("Unexpected VV vote parameters")
    for key, tensor in state.items():
        if (not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided
                or tensor.shape != expected[key].shape or tensor.dtype != expected[key].dtype
                or tensor.device.type != "cpu" or not tensor.isfinite().all()):
            raise ValueError(f"Invalid VV vote parameter {key}")
    model.load_state_dict(state, strict=True)
    return model.eval()


def restore(fits, mode, seed, manifest):
    path = fits/f"{mode}-{seed}.pt"
    spec = json.loads(path.with_suffix(".json").read_bytes())
    if (spec["checkpoint"] != sha(path) or spec["cross"] != (mode == "cross") or spec["seed"] != seed
            or spec["manifest"] != manifest or spec["steps"] != 3000):
        raise ValueError("Mismatched model metadata")
    state = torch.load(path, map_location="cpu", weights_only=True)
    return from_state(state, spec["cross"]), spec


@torch.inference_mode()
def refine(data, size, model=None, *, geometry_only=False):
    a, x, votes = data
    result = a.copy()
    if model is not None:
        delta, edges = model(x, votes)
        if not geometry_only:
            result[:, 4] = (x[:, 0]+delta/3).sigmoid().numpy()
    else:
        edges = weighted(x, votes)
    result[:, :4] += edges.numpy()*np.tile(np.maximum(.1, a[:, 2:4]-a[:, :2]), (1, 2))
    result[:, :4] = result[:, :4].clip(0, np.tile(size, 2))
    result = result[(result[:, 2:4] > result[:, :2]).all(1)]
    return result[np.argsort(-result[:, 4], kind="stable")]


def evaluate(root, train_folder, fits, validation, output, mode, seed):
    train_data = json.loads((train_folder/"manifest.json").read_bytes())
    inputs = json.loads((validation/"manifest.json").read_bytes())
    if (any(train_data[k] != inputs[k] for k in ("weights", "version", "model"))
            or len(train_data["images"]) != 1024
            or {r["image"] for r in train_data["images"].values()} &
               {r["image"] for r in inputs["images"].values()}):
        raise ValueError("Unexpected validation source")
    frames = data17.read_split(root, "val")
    if len(frames) != 548:
        raise ValueError("Incomplete validation")
    model = None
    checkpoint = None
    if mode in ("single", "cross", "geometry"):
        model, stats = restore(fits, "cross" if mode == "geometry" else mode, seed,
                               sha(train_folder/"manifest.json"))
        checkpoint = stats["checkpoint"]
    elif mode != "weighted" or seed is not None:
        raise ValueError("Invalid baseline")
    output.mkdir(parents=True, exist_ok=False)
    dest = output/"predictions.jsonl"
    sizes, predictions, latencies = {}, {}, []
    with dest.open("x") as stream:
        for i, (frame, size, rows) in enumerate(base.read(validation, frames)):
            if not i:
                refine(features(rows, size), size, model, geometry_only=mode == "geometry")
            before = time.perf_counter()
            merged = refine(features(rows, size), size, model, geometry_only=mode == "geometry")
            latencies.append((time.perf_counter()-before)*1000)
            sizes[frame.name] = size
            dt = base.detections(merged)
            predictions[frame.name] = dt
            print(json.dumps(dict(name=frame.name, rows=dt, size=size, ms=latencies[-1]),
                             separators=(",", ":"), allow_nan=False), file=stream)
    metrics = vismetric17.score({r.name: r.rows for r in frames}, predictions, image_sizes=sizes)
    write(output/"report.json", dict(mode=mode, seed=seed, metrics=metrics, checkpoint=checkpoint,
                                     predictions=sha(dest), manifest=sha(validation/"manifest.json"),
                                     merge_ms=float(np.median(latencies)), p95_ms=float(np.percentile(latencies, 95))))
    print(mode, seed, metrics["ap"], metrics["per_class"]["1"]["ap"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "evaluate"))
    for name in ("root", "train-folder", "fits"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--mode", choices=("single", "cross", "geometry", "weighted"))
    parser.add_argument("--seed", type=int, choices=base.SEEDS)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.action == "train":
        train(args.root, args.train_folder, args.fits)
    elif args.mode and args.validation and args.output:
        evaluate(args.root, args.train_folder, args.fits, args.validation, args.output, args.mode, args.seed)
    else:
        parser.error("Supply --mode, --validation and --output for evaluation")
