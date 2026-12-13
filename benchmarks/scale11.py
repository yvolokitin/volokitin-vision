"""Paired CPU training of a height-conditioned width and height regressor."""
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

from . import detail09 as train09
from . import detail09_net as net
from .rank10 import sha
from volokitin_vision.datasets.coco import _load_split

METHODS = ("baseline", "aux", "scale")
SEEDS = (42, 17, 91)
STEPS = 3000
BOUNDARY = 12.
WEIGHT = .25
FORMAT = "vv-scale11/1"
TRAIN = "2cf2ed841c40762ec7dfb2a27e766cb7c94555854e0ff0f1c9618dad3917b2af"


class _Projection(nn.Sequential):
    """Keep the original parameter order for the gradient clipping reduction."""

    def forward(self, features):
        return super().forward(features), features


class ScaleNet(nn.Module):
    """Identical initial outputs in all arms. The gate never receives ground truth."""

    def __init__(self, method, anchor=net.ANCHOR):
        super().__init__()
        if method not in METHODS:
            raise ValueError(f"Unknown localization method: {method}")
        self.method = method
        self.anchor = tuple(anchor)
        self.body = net.CenterNet09("detail", anchor)
        original = self.body.head[-1]
        self.body.head[-1] = _Projection(original)
        self.extra = nn.Conv2d(original.in_channels, 3, 1)
        nn.init.zeros_(self.extra.weight)
        nn.init.zeros_(self.extra.bias)

    def outputs(self, rgb):
        raw, features = self.body(rgb)
        if self.method == "baseline":
            return raw, None
        extra = self.extra(features)
        logit = extra[:, :1]
        if self.method == "scale":
            raw = mix(raw, logit, extra[:, 1:])
        return raw, logit

    def forward(self, rgb):
        return self.outputs(rgb)[0]


def mix(raw, logit, delta):
    """Interpolate s+d and s-d before the common bounded log-size transform."""
    size = raw[:, 3:] + (2*logit.sigmoid()-1)*delta
    return torch.cat((raw[:, :3], size), dim=1)


def gate_loss(logit, target, anchor_height):
    """Supervise assigned centers only, using the same loss mask as Pilot 09."""
    m = net.HALO // net.STRIDE
    region = target[:, :, m:-m, m:-m]
    positive = region[:, 0]
    tiny = (region[:, 4] < math.log(BOUNDARY/anchor_height)).to(logit.dtype)
    values = F.binary_cross_entropy_with_logits(logit[:, 0, m:-m, m:-m], tiny, reduction="none")
    return (positive * values).sum() / positive.sum().clamp(min=1.)


def state_hash(model):
    """Digest tensor values, independent of serialization or training method names."""
    h = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        h.update(f"{name}/{value.dtype}/{tuple(value.shape)}".encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def train(method, frames, seed, steps, output):
    if steps < 1:
        raise ValueError("Expected positive step count")
    positives = [i for i, frame in enumerate(frames) if frame.boxes]
    if not positives:
        raise ValueError("No training boxes")
    loaded = [(train09._pixels(f), [box for _, box in f.boxes]) for f in frames]
    rng = random.Random(seed)
    anchor = net.training_anchor(frames)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = ScaleNet(method, anchor)
    initial = state_hash(model)
    batches = hashlib.sha256()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    history = []
    for step in range(steps):
        samples = []
        for i in range(train09.BATCH):
            positive = i % 2 == 0
            idx = rng.choice(positives) if positive else rng.randrange(len(frames))
            samples.append(train09._crop(*loaded[idx], rng, positive, False, anchor))
        rgb, target = (np.stack(items) for items in zip(*samples))
        batches.update(rgb)
        batches.update(target)
        pixels = torch.from_numpy(rgb).permute(0, 3, 1, 2)
        truth = torch.from_numpy(target)
        lr = .002 * (.1 + .9 * .5 * (1 + math.cos(math.pi * step / steps)))
        optimizer.param_groups[0]["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        raw, logit = model.outputs(pixels)
        loss = net.objective(raw, truth)
        if logit is not None:
            loss = loss + WEIGHT * gate_loss(logit, truth, anchor[1])
        if not torch.isfinite(loss):
            raise ValueError(f"Nonfinite loss at update {step+1}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        optimizer.step()
        if step == 0 or (step+1) % 100 == 0 or step+1 == steps:
            history.append(dict(step=step+1, loss=loss.item(), learning_rate=lr))
            print(json.dumps(history[-1], allow_nan=False), flush=True)

    spec = dict(format=FORMAT, method=method, seed=seed, steps=steps, height_boundary=BOUNDARY,
                gate_weight=WEIGHT, train_sha256=train09._identity(frames), anchor=anchor,
                initial_sha256=initial, batches_sha256=batches.hexdigest(), final_sha256=state_hash(model))
    path = output / "model.pt"
    with path.open("xb") as file:
        torch.save(dict(spec=spec, weights=model.state_dict()), file)
    report = dict(**spec, history=history, torch=str(torch.__version__), checkpoint_sha256=sha(path),
                  parameters=sum(p.numel() for p in model.parameters()))
    train09._write(output / "report.json", report)
    return report


def restore(folder, train_frames):
    """Load a completed run and bind the model to its original training split."""
    report = json.loads((folder / "report.json").read_bytes())
    path = folder / "model.pt"
    if sha(path) != report["checkpoint_sha256"]:
        raise ValueError("Checkpoint digest differs")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    spec = checkpoint["spec"]
    if (spec["format"] != FORMAT or spec["height_boundary"] != BOUNDARY or spec["gate_weight"] != WEIGHT
            or spec["train_sha256"] != train09._identity(train_frames)
            or tuple(spec["anchor"]) != net.training_anchor(train_frames)
            or any(report[k] != v for k, v in json.loads(json.dumps(spec)).items())):
        raise ValueError("Incompatible checkpoint metadata or training data")
    model = ScaleNet(spec["method"], spec["anchor"])
    model.load_state_dict(checkpoint["weights"], strict=True)
    if state_hash(model) != spec["final_sha256"]:
        raise ValueError("Model parameters differ")
    return model.eval(), report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--locked", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    categories, train_frames = _load_split((args.dataset / "train").resolve(strict=True))
    if [(c.category_id, c.name) for c in categories] != [(1, "person")]:
        parser.error("Expected person, ID 1")
    if args.locked and (args.seed not in SEEDS or args.steps != STEPS or train09._identity(train_frames) != TRAIN):
        parser.error("Training data, seed or step count differs from Pilot 11")
    args.output.mkdir(parents=True, exist_ok=False)
    train(args.method, train_frames, args.seed, args.steps, args.output)


if __name__ == "__main__":
    main()
