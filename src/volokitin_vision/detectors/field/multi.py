"""Multi-level VV Field. The context tower and subpixel branch are trained for detection.

The grids use source strides 4, 8, 16 and optionally 32. A weighted
quality target links confidence to overlap. The original classification head
and final ImageNet stage are discarded.
"""

from __future__ import annotations

import math
from functools import partial

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .net import conv, digest

FORMAT = "vv-field-multi/1"
WIDE_FORMAT = "vv-field-wide/1"
IMAGE50 = "11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca"
STEPS = (4, 8, 16)
# Square root of source box area is the level selector.
BANDS = ((0, 42), (32, 100), (80, float("inf")))


class Head(nn.Module):
    def __init__(self, width, classes):
        super().__init__()
        self.detect = nn.Sequential(conv(width, width), nn.Conv2d(width, classes, 1))
        self.geom = nn.Sequential(conv(width, width), nn.Conv2d(width, 5, 1))
        nn.init.constant_(self.detect[-1].bias, -4.6)
        nn.init.normal_(self.detect[-1].weight, std=0.01)
        nn.init.zeros_(self.geom[-1].bias)
        nn.init.normal_(self.geom[-1].weight, std=0.01)

    def forward(self, x):
        return self.detect(x), self.geom(x)


class Multi(nn.Module):
    """Three dense detectors share image features and exchange context before prediction."""

    steps = STEPS
    bands = BANDS

    def __init__(self, names, backbone=None):
        super().__init__()
        from torchvision.models import resnet50

        self.names = tuple(names)
        if (
            not self.names
            or len(set(self.names)) != len(self.names)
            or any(not isinstance(s, str) or not s.strip() for s in self.names)
        ):
            raise ValueError("Bad vocabulary")
        r = resnet50(weights=None)
        if backbone:
            if digest(backbone) != IMAGE50:
                raise ValueError("Unexpected ResNet-50 weights")
            r.load_state_dict(
                torch.load(backbone, weights_only=True, map_location="cpu")
            )
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1)
        self.mid = r.layer2
        self.deep = r.layer3
        self.reduce4 = conv(256, 40, 1)
        self.reduce8 = conv(512, 80, 1)
        self.reduce16 = conv(1024, 128, 1)
        self.context = nn.Sequential(conv(128, 96, stride=2), conv(96, 96))
        self.join16 = nn.Sequential(conv(224, 112, 1), conv(112, 96))
        self.join8 = nn.Sequential(conv(176, 96, 1), conv(96, 80))
        self.detail = conv(48, 16, 1)
        self.join4 = nn.Sequential(conv(136, 64, 1), conv(64, 48))
        self.feedback8 = conv(48, 32, stride=2)
        self.refine8 = conv(112, 80, 1)
        self.feedback16 = conv(80, 48, stride=2)
        self.refine16 = conv(144, 96, 1)
        self.heads = nn.ModuleList(Head(k, len(names)) for k in (48, 80, 96))
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255
        )

    def features(self, rgb):
        def join(a, b):
            return torch.cat((a, F.interpolate(b, scale_factor=2.0, mode="nearest")), 1)

        x = (rgb.float() - self.mean) / self.std
        low = F.avg_pool2d(x, 2)
        residual = x - F.interpolate(low, scale_factor=2.0, mode="nearest")
        detail = self.detail(F.pixel_unshuffle(residual, 4))
        a = self.stem(x)
        b = self.mid(a)
        c = self.reduce16(self.deep(b))
        p16 = self.join16(join(c, self.context(c)))
        p8 = self.join8(join(self.reduce8(b), p16))
        p4 = self.join4(join(torch.cat((detail, self.reduce4(a)), 1), p8))
        p8 = self.refine8(torch.cat((p8, self.feedback8(p4)), 1))
        p16 = self.refine16(torch.cat((p16, self.feedback16(p8)), 1))
        return p4, p8, p16

    def forward(self, rgb):
        return [head(p) for head, p in zip(self.heads, self.features(rgb), strict=True)]


class Wide(Multi):
    """Reserve a coarse grid for long objects while keeping the detail path intact."""

    steps = (*STEPS, 32)
    bands = (*BANDS[:2], (80, 224), (176, float("inf")))

    def __init__(self, names, backbone=None):
        super().__init__(names, backbone)
        self.heads.append(Head(96, len(names)))
        # Pool at the new cell centers. Start with an identity shortcut and
        # learn corrections using samples three coarse cells away in each axis.
        self.expand32 = nn.Sequential(
            nn.Conv2d(96, 96, 3, padding=3, dilation=3, bias=False),
            nn.BatchNorm2d(96),
        )
        nn.init.zeros_(self.expand32[1].weight)

    def features(self, rgb):
        features = super().features(rgb)
        coarse = F.avg_pool2d(features[-1], 2)
        return (*features, coarse + self.expand32(coarse))


def widen(model):
    """Extend a CPU three-level checkpoint, copying its coarse head once."""
    if type(model) is not Multi:
        raise ValueError("Expected a three-level VV Field model")
    wide = Wide(model.names)
    state = wide.state_dict()
    state.update(model.state_dict())
    wide.load_state_dict(state, strict=True)
    wide.heads[3].load_state_dict(model.heads[2].state_dict())
    return wide.train(model.training)


def encoder(model, *, compact=False):
    """Pack targets in the same level order used by forward and decode."""
    return partial(targets, steps=model.steps, bands=model.bands, compact=compact)


def targets(
    data,
    ignored,
    side,
    classes,
    valid,
    *,
    min_axis=2,
    steps=STEPS,
    bands=BANDS,
    compact=False,
):
    """All levels packed into one tensor. Resolve conflicts by distance to center."""
    total = sum((side // stride) ** 2 for stride in steps)
    if compact and len(data) > total:
        raise ValueError("Too many instance IDs for the compact grid")
    out = np.zeros((8 if compact else classes + 6, total), np.float32)
    offset = 0
    a, b, c, d = valid
    cls, l, t, r, bot = data.T
    # Validate labels while they are still on the CPU. Invalid indices can
    # otherwise corrupt dense geometry channels or fail inside a GPU scatter.
    if not np.all((cls >= 0) & (cls < classes) & (cls == np.floor(cls))):
        raise ValueError("Expected integer class indices in [0, classes)")
    width = r - l
    height = bot - t
    size = np.sqrt(width * height)
    for stride, (lo, hi) in zip(steps, bands, strict=True):
        s = side // stride
        end = offset + s * s
        plane = out[:, offset:end].reshape(-1, s, s)
        offset = end
        xy = (np.arange(s) + 0.5) * stride
        inside = ((a <= xy) & (xy < c))[None, :] & ((b <= xy) & (xy < d))[:, None]
        plane[-1] = inside
        for x, y, right, bottom in ignored:
            if right > 0 and bottom > 0:
                plane[
                    -1,
                    max(0, int(y // stride)) : math.ceil(bottom / stride),
                    max(0, int(x // stride)) : math.ceil(right / stride),
                ] = 0
        x = (l + r) * (0.5 / stride)
        y = (t + bot) * (0.5 / stride)
        keep = (
            (size >= lo)
            & (size < hi)
            & (x * stride >= a)
            & (x * stride < c)
            & (y * stride >= b)
            & (y * stride < d)
            & (width >= min_axis)
            & (height >= min_axis)
        )
        if not keep.any():
            continue
        k, w, h, x, y = [e[keep] for e in (cls, width, height, x, y)]
        # Give small targets multiple cells without sacrificing their true offsets.
        ij = np.array([-1, 0, 1])
        i = x[:, None].astype(int) + np.tile(ij, 3)
        j = y[:, None].astype(int) + np.repeat(ij, 3)
        dx = x[:, None] - i - 0.5
        dy = y[:, None] - j - 0.5
        dist = dx * dx + dy * dy
        eligible = (i >= 0) & (j >= 0) & (i < s) & (j < s) & (dist <= 2.25)
        eligible &= np.abs(dx) < np.clip(w[:, None] / (stride * 2.5), 0.62, 1.5)
        eligible &= np.abs(dy) < np.clip(h[:, None] / (stride * 2.5), 0.62, 1.5)
        eligible &= inside[j.clip(0, s - 1), i.clip(0, s - 1)]
        aa, bb = np.nonzero(eligible)
        order = np.argsort(dist[aa, bb], kind="stable")
        aa, bb = aa[order], bb[order]
        _, first = np.unique(j[aa, bb] * s + i[aa, bb], return_index=True)
        aa, bb = aa[first], bb[first]
        u = i[aa, bb]
        v = j[aa, bb]
        if compact:
            plane[0, v, u] = k[aa]
            # One training label can span two levels. Preserve its identity.
            plane[1, v, u] = np.flatnonzero(keep)[aa] + 1
        else:
            plane[k[aa].astype(int), v, u] = 1
        plane[-6:, v, u] = np.stack(
            (
                dx[aa, bb],
                dy[aa, bb],
                np.log(w[aa] / (stride * 6)),
                np.log(h[aa] / (stride * 6)),
                np.exp(-0.6 * dist[aa, bb]),
                np.ones(len(aa)),
            )
        )
    return out


@torch.no_grad()
def redistribute(mass, instance, quality, confidence, mix):
    """Reweight existing positives while preserving each object's total weight."""
    weight = mass * quality.clamp(min=0.05).pow(4) * confidence.clamp(min=0.01).sqrt()
    # Spread zero contributions across bins. Otherwise nearly every background
    # cell in a 640 crop issues an atomic addition to the same address.
    cell = torch.arange(mass.shape[1], device=mass.device)
    instance = torch.where(mass > 0, instance, cell)

    def totals(x):
        acc = x.new_zeros((x.shape[0], x.shape[1] + 1))
        return acc.scatter_add_(1, instance, x).gather(1, instance)

    adjusted = weight * (totals(mass) / totals(weight).clamp(min=1e-12))
    return mass.lerp(adjusted, mix)


def loss(outputs, target, align, *, compact=False, rank_mix=0.0):
    """Learn a score target from detached achieved overlap after a soft warmup."""
    scores, boxes = [
        torch.cat([a.flatten(2) for a in levels], 2).float() for levels in zip(*outputs)
    ]
    batch, classes, cells = scores.shape
    expected = (batch, 8 if compact else classes + 6, cells)
    if target.shape != expected:
        raise ValueError(f"Expected target shape {expected}, got {tuple(target.shape)}")
    truth, mass, mask = target[:, -6:-2], target[:, -2], target[:, -1]
    if not 0 <= rank_mix <= 1 or (rank_mix and not compact):
        raise ValueError(
            "Instance reweighting requires compact targets and a valid mix"
        )
    if compact:
        classes = target[:, 0:1].long()
        binary = torch.zeros_like(scores).scatter_(
            1, classes, (mass[:, None] > 0).float()
        )
    else:
        binary = target[:, :-6]
    normalizer = mass.sum().clamp(min=1)

    def edges(z):
        wh = z[:, 2:4].clamp(-5, 5).exp() * 3
        return z[:, :2] - wh, z[:, :2] + wh

    def area(x):
        return x[:, 0] * x[:, 1]

    l, r = edges(boxes)
    a, b = edges(truth)
    inter = area((torch.minimum(r, b) - torch.maximum(l, a)).clamp(min=0))
    union = (area(r - l) + area(b - a) - inter).clamp(min=1e-6)
    enclosure = area(torch.maximum(r, b) - torch.minimum(l, a)).clamp(min=1e-6)
    iou = inter / union
    giou = iou - (enclosure - union) / enclosure
    quality = iou.detach().clamp(0, 1)
    if rank_mix:
        confidence = scores.detach().gather(1, classes).squeeze(1).sigmoid()
        mass = redistribute(mass, target[:, 1].long(), quality, confidence, rank_mix)
    soft = (1 - align) + align * (0.2 + 0.8 * quality)
    target_score = binary * soft[:, None]
    ce = F.binary_cross_entropy_with_logits(scores, target_score, reduction="none")
    probability = scores.sigmoid()
    mod = (probability - target_score).square()
    classification = (
        ce * (mod * (mask[:, None] - binary) + binary * (mod + 0.1) * mass[:, None])
    ).sum()
    q = F.binary_cross_entropy_with_logits(boxes[:, 4], quality, reduction="none")
    offset = F.smooth_l1_loss(boxes[:, :4], truth, reduction="none", beta=0.25).sum(1)
    localization = ((2 * (1 - giou) + 0.5 * offset + q) * mass).sum()
    return (classification + localization) / normalizer
