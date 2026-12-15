"""Dense, zero-initialized corrections to the four edges of VV Field Wide boxes."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from volokitin_vision.detectors.field import multi

from .field_edges_cache import WIDTHS

FORMAT = "vv-field-edges/1"
BINS = (0.01, 0.025, 0.05, 0.08, 0.13, 0.20, 0.30, 0.48)
ARMS = ("dfl", "scalar")


def offsets(raw, arm):
    """Return left, top, right, bottom shifts in fractions of the predicted width/height."""
    if arm == "scalar":
        return BINS[-1] * torch.tanh(raw)
    if arm != "dfl":
        raise ValueError("Unknown edge arm")
    probability = raw.unflatten(-1, (4, 2 * len(BINS) + 1)).softmax(-1)
    # Symmetric pairs cancel exactly at initialization, even on accelerators.
    left, _, right = probability.split((len(BINS), 1, len(BINS)), -1)
    return ((right - left.flip(-1)) * raw.new_tensor(BINS)).sum(-1)


def apply_offsets(geom, delta):
    """Update center and log extent in the exact parameterization expected by decode."""
    size = 6 * geom[..., 2:4].clamp(-5, 5).exp()
    lower, upper = delta.chunk(2, -1)
    center = geom[..., :2] + 0.5 * size * (lower + upper)
    # |delta| <= .48 so even opposite saturated shifts leave >= 4% of the size.
    extent = geom[..., 2:4] + torch.log1p(upper - lower)
    return torch.cat((center, extent, geom[..., 4:]), -1)


def corners(t):
    half = t[..., 2:4].clamp(-5, 5).exp() * 3
    return torch.cat((t[..., :2] - half, t[..., :2] + half), -1)


def overlaps(pred, gt):
    p, q = pred.chunk(2, -1)
    l, r = gt.chunk(2, -1)
    inter = (torch.minimum(q, r) - torch.maximum(p, l)).clamp(min=0).prod(-1)
    union = ((q - p).prod(-1) + (r - l).prod(-1) - inter).clamp(min=1e-6)
    outer = (torch.maximum(q, r) - torch.minimum(p, l)).prod(-1).clamp(min=1e-6)
    iou = inter / union
    return iou, iou - (outer - union) / outer


def dfl(raw, desired):
    """Linear interpolation between adjacent nonuniform bin centers."""
    nodes = raw.new_tensor((*(-x for x in reversed(BINS)), 0.0, *BINS))
    v = desired.detach().clamp(-BINS[-1], BINS[-1])
    hi = torch.searchsorted(nodes, v.contiguous()).clamp(1, len(nodes) - 1)
    weight = (v - nodes[hi - 1]) / (nodes[hi] - nodes[hi - 1])
    nll = -raw.unflatten(-1, (4, len(nodes))).log_softmax(-1)

    def take(index):
        return nll.gather(-1, index.unsqueeze(-1)).squeeze(-1)

    return torch.lerp(take(hi - 1), take(hi), weight)


def loss(raw, arm, base, gt, mass):
    """Supervise assigned cells only. Classification and quality logits stay unchanged."""
    delta = offsets(raw, arm)
    edges = corners(base)
    size = edges[:, 2:] - edges[:, :2]
    shift = (gt - edges) / size.repeat(1, 2)
    if arm == "dfl":
        auxiliary = dfl(raw, shift)
    else:
        auxiliary = F.smooth_l1_loss(
            delta, shift.clamp(-BINS[-1], BINS[-1]), beta=0.05, reduction="none"
        )
    pred = corners(apply_offsets(base, delta))
    _, giou = overlaps(pred, gt)
    return (
        (2 * (1 - giou) + 0.5 * auxiliary.mean(-1)) * mass
    ).sum() / mass.sum().clamp(min=1e-6)


class Corrections(nn.Module):
    """One linear projection per level, equivalent to a 1x1 convolution at inference."""

    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError("Unknown edge arm")
        self.arm = arm
        channels = 4 * (2 * len(BINS) + 1) if arm == "dfl" else 4
        self.levels = nn.ModuleList(nn.Linear(c, channels) for c in WIDTHS)
        for layer in self.levels:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, level, features, geom):
        raw = self.levels[level](features.movedim(1, -1))
        refined = apply_offsets(geom.movedim(1, -1), offsets(raw, self.arm))
        return refined.movedim(-1, 1)


class Refined(nn.Module):
    """Use the original Field decoder and a single feature pyramid forward pass."""

    steps = multi.Wide.steps

    def __init__(self, parent, branch):
        super().__init__()
        if not isinstance(parent, multi.Wide):
            raise TypeError("Edge corrections require a Wide checkpoint")
        self.parent = parent
        self.branch = branch

    def forward(self, images):
        out = []
        grids = self.parent.features(images)
        for i, (p, head) in enumerate(zip(grids, self.parent.heads, strict=True)):
            logits = head.detect(p)
            h = head.geom[0](p)
            out.append((logits, self.branch(i, h, head.geom[1](h))))
        return out
