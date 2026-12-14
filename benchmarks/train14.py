"""Train controlled spatial heads on the exact independent Pilot 11 crops."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from volokitin_vision.datasets.coco import _load_split
from . import detail09, detail09_net as net, scale11
from .rank10 import sha

HEADS = ("original", "coarse", "dense")
CONTEXTS = ("off", "local", "pyramid")
FORMAT = "vv-spatial/1"


class Context(nn.Module):
    """Residual block with a learned gate between local and contextual features."""

    def __init__(self, pyramid):
        super().__init__()
        self.pyramid = pyramid
        self.mix = nn.Sequential(nn.Conv2d(32, 32, 3, padding=1, groups=32, bias=False),
                                 nn.BatchNorm2d(32), nn.SiLU(), nn.Conv2d(32, 32, 1))
        self.gate = nn.Conv2d(32, 32, 1)

    def forward(self, x):
        z = F.avg_pool2d(x, 2) if self.pyramid else x
        z = self.mix(z)
        if self.pyramid:
            z = F.interpolate(z, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return x + self.gate(x).sigmoid() * z


class SpatialNet(nn.Module):
    """Four channel groups are either pooled as experts or given separate centers."""

    def __init__(self, head, context="off", anchor=net.ANCHOR):
        super().__init__()
        if head not in HEADS or context not in CONTEXTS:
            raise ValueError("Invalid spatial model")
        self.head, self.context = head, context
        self.anchor = tuple(anchor)
        self.stride = 2 if head == "dense" else 4
        self.body = net.CenterNet09("detail", anchor)
        if head != "original":
            layer = nn.Conv2d(32, 20, 1)
            nn.init.zeros_(layer.bias)
            with torch.no_grad():
                layer.bias[:4].fill_(-4.)
            self.body.head[-1] = layer
        if context != "off":
            self.body.head.insert(2, Context(context == "pyramid"))

    def forward(self, rgb):
        raw = self.body(rgb)
        if self.head == "original":
            return raw
        if self.head == "dense":
            return F.pixel_shuffle(raw, 2)
        groups = raw.unflatten(1, (5, 4))
        return (groups * groups[:, :1].softmax(2)).sum(2)


def refine(target):
    """Retain the original centers, including neighbors allocated for collisions."""
    if target.ndim != 4 or target.shape[1] != 5:
        raise ValueError("Expected NCHW encoded targets")
    n, _, h, w = target.shape
    out = np.zeros((n, 5, h*2, w*2), dtype=target.dtype)
    batch, row, col = np.where(target[:, 0] > 0)
    # Choose the closest child of the *assigned* parent. Even on a collision
    # the parent remains unique. Keep the same offset bounds in physical pixels.
    for k, j, i in zip(batch, row, col, strict=True):
        _, dx, dy, lw, lh = target[k, :, j, i]
        u, v = int(dx >= 0), int(dy >= 0)
        out[k, :, j*2+v, i*2+u] = 1., dx+.25-.5*u, dy+.25-.5*v, lw, lh
    return out


def loss(raw, target, stride):
    if stride == 4:
        return net.objective(raw, target)
    if stride != 2 or raw.shape != target.shape:
        raise ValueError("Unexpected stride or target geometry")
    # Keep offsets in units of four source pixels in both arms. Exclude the
    # same halo and avoid applying localization transforms to empty locations.
    m = net.HALO // stride
    raw, target = (t[:, :, m:-m, m:-m] for t in (raw, target))
    sign_score = (1 - 2*target[:, 0]) * raw[:, 0]
    cls = F.softplus(sign_score) * sign_score.sigmoid().square()
    pos = target[:, 0].bool()
    pred = net.geometry(raw[:, 1:].permute(0, 2, 3, 1)[pos])
    truth = target[:, 1:].permute(0, 2, 3, 1)[pos]
    loc = F.smooth_l1_loss(pred, truth, reduction="sum", beta=.25)
    return (cls.sum() + loc) / pos.sum().clamp(min=1)


def train(frames, output, head, context, seed, steps):
    if steps < 1:
        raise ValueError("Expected positive step count")
    anchor = net.training_anchor(frames)
    rng = random.Random(seed)
    torch.manual_seed(seed)
    model = SpatialNet(head, context, anchor)
    initial = scale11.state_hash(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    loaded = [(detail09._pixels(f), [b for _, b in f.boxes]) for f in frames]
    positives = [i for i, f in enumerate(frames) if f.boxes]
    batches = hashlib.sha256()
    history = []
    for step in range(steps):
        samples = []
        for i in range(detail09.BATCH):
            positive = i % 2 == 0
            idx = rng.choice(positives) if positive else rng.randrange(len(frames))
            samples.append(detail09._crop(*loaded[idx], rng, positive, False, anchor))
        rgb, target = (np.stack(items) for items in zip(*samples))
        batches.update(rgb)
        batches.update(target)
        pixels = torch.from_numpy(rgb).permute(0, 3, 1, 2)
        truth = torch.from_numpy(refine(target) if model.stride == 2 else target)
        lr = .002 * (.1 + .9 * .5 * (1 + math.cos(math.pi * step / steps)))
        optimizer.param_groups[0]["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        objective = loss(model(pixels), truth, model.stride)
        objective.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        optimizer.step()
        if step == 0 or (step+1) % 100 == 0 or step+1 == steps:
            history.append(dict(step=step+1, loss=objective.item(), learning_rate=lr))
            print(json.dumps(history[-1], allow_nan=False), flush=True)
    spec = dict(format=FORMAT, head=head, context=context, seed=seed, steps=steps,
                train_sha256=detail09._identity(frames), anchor=list(anchor),
                initial_sha256=initial, batches_sha256=batches.hexdigest(), final_sha256=scale11.state_hash(model))
    path = output / "model.pt"
    with path.open("xb") as file:
        torch.save(dict(spec=spec, weights=model.state_dict()), file)
    report = dict(**spec, history=history, torch=str(torch.__version__), checkpoint_sha256=sha(path),
                  parameters=sum(p.numel() for p in model.parameters()))
    detail09._write(output / "report.json", report)
    return report


def restore(folder, frames):
    report = json.loads((folder/"report.json").read_bytes())
    if report["format"] == scale11.FORMAT:
        model, report = scale11.restore(folder, frames)
        if model.method != "baseline":
            raise ValueError("Expected the independent reference")
        model.stride = 4
        return model, dict(report, head="original", context="off")
    path = folder / "model.pt"
    if sha(path) != report["checkpoint_sha256"]:
        raise ValueError("Changed model file")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    spec = payload["spec"]
    if (spec["format"] != FORMAT or spec["train_sha256"] != detail09._identity(frames)
            or tuple(spec["anchor"]) != net.training_anchor(frames)
            or any(report[k] != v for k, v in spec.items())):
        raise ValueError("Training data or model description differs")
    model = SpatialNet(spec["head"], spec["context"], spec["anchor"])
    model.load_state_dict(payload["weights"], strict=True)
    if scale11.state_hash(model) != spec["final_sha256"]:
        raise ValueError("Changed model parameters")
    return model.eval(), report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--head", choices=HEADS, required=True)
    parser.add_argument("--context", choices=CONTEXTS, default="off")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, default=scale11.STEPS)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    categories, frames = _load_split((args.dataset / "train").resolve(strict=True))
    if [(c.category_id, c.name) for c in categories] != [(1, "person")]:
        parser.error("Expected only person ID 1")
    args.output.mkdir(parents=True, exist_ok=False)
    train(frames, args.output, args.head, args.context, args.seed, args.steps)


if __name__ == "__main__":
    main()
