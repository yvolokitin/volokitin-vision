"""Small supervised window scorers for offline pilot experiments.

Inference needs the coarse detections and RGB statistics only. Labels are
computed on training frames after replaying one window at a time.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from volokitin_vision.evaluation import match
from volokitin_vision.tiling import nms
from .routing import IOU, SCORE, _inside

FEATURES = ("x", "y", "edge", "gradient", "relative_gradient", "count", "peak",
            "mass", "weak_mass", "height")
OBJECTIVES = ("density", "miss", "gain")
SEEDS = (17, 42, 91)


def features(windows, gradients, coarse):
    """Fixed feature order. Include weak coarse evidence down to the record floor."""
    width, height = max(w[2] for w in windows), max(w[3] for w in windows)
    peak = max(gradients) or 1
    rows = []
    for w, g in zip(windows, gradients, strict=True):
        x, y, x2, y2 = w
        hits = [d for d in coarse if _inside(d.xyxy, w)]
        strong = [d for d in hits if d.score > SCORE]
        rows.append([(x + x2) / (2 * width), (y + y2) / (2 * height),
                     int(x == 0 or y == 0 or x2 == width or y2 == height),
                     g, g / peak, len(strong), max((d.score for d in hits), default=0),
                     sum(d.score for d in strong), sum(d.score for d in hits if d.score <= SCORE),
                     max((d.xyxy[3] - d.xyxy[1] for d in hits), default=0) / height])
    return np.asarray(rows, dtype=np.float32)


def merge(windows, selected, coarse, proposals, *, iou=IOU):
    active = set(selected)
    regions = [windows[i] for i in active]
    keep = [d for d in coarse if not any(_inside(d.xyxy, w) for w in regions)]
    keep.extend(d for d in proposals if d.tile_id in active)
    return nms(keep, iou)


def labels(windows, truth, coarse, proposals, *, limit=None):
    """Counts use original GT centres. Gain includes losses and changes in FP."""
    base = [d for d in coarse if d.score > SCORE]
    fine = [d for d in proposals if d.score > SCORE]
    before, fp, missed = match(truth, base, IOU)
    rows = []
    for i, win in enumerate(windows):
        after, extra, _ = match(truth, merge(windows, [i], base, fine)[:limit], IOU)
        rows.append([sum(_inside(b, win) for b in truth),
                     sum(_inside(truth[j], win) for j in missed),
                     len(after) - len(before) - 0.5 * (len(extra) - len(fp))])
    return np.asarray(rows, dtype=np.float32)


def _net():
    from torch import nn
    return nn.Sequential(nn.Linear(len(FEATURES), 16), nn.SiLU(), nn.Linear(16, 1))


class WindowScorer:
    """One CPU regressor per target. Feature normalization is train-only."""

    def __init__(self, mean, scale, model):
        self.mean, self.scale, self.model = mean, scale, model.eval()

    def rank(self, x):
        import torch
        with torch.no_grad():
            scores = self.model((torch.as_tensor(x, dtype=torch.float32) - self.mean) / self.scale)
        return sorted(range(len(x)), key=lambda i: -float(scores[i, 0]))

    def save(self, path, objective, seed):
        import torch
        with Path(path).open("xb") as f:
            torch.save(dict(features=FEATURES, objective=objective, seed=seed, mean=self.mean,
                            scale=self.scale, state=self.model.state_dict()), f)

    @classmethod
    def load(cls, path):
        import torch
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        if ckpt["features"] != FEATURES or ckpt["objective"] not in OBJECTIVES:
            raise ValueError("Incompatible scorer")
        model = _net()
        model.load_state_dict(ckpt["state"], strict=True)
        return cls(ckpt["mean"], ckpt["scale"], model)


def train(x, y, seed, steps=120):
    """Run a deterministic full-batch fit. Refuse an unidentifiable objective."""
    import torch

    if not len(x) or len(x) != len(y) or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Invalid training rows")
    if np.ptp(y) == 0:
        raise ValueError("Constant target")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = _net()
    data = torch.as_tensor(x, dtype=torch.float32)
    target = torch.as_tensor(y, dtype=torch.float32)
    mean = data.mean(0)
    scale = data.std(0, unbiased=False)
    scale[scale < 1e-5] = 1
    data = (data - mean) / scale
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    history = []
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = (model(data).flatten() - target).square().mean()
        if not math.isfinite(loss.item()):
            raise ValueError("Nonfinite regression loss")
        history.append(loss.item())
        loss.backward()
        optimizer.step()
    return WindowScorer(mean, scale, model), history
