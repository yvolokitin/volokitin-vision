"""VV Field: a source-pixel detector with fused local and contextual features.

The only pretrained layers come from an ImageNet classifier. Detection has
no teacher or external proposal dependency. Training and evaluation live in
separate entry points to keep the checkpoint usable without training data.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

STRIDE = 4
FORMAT = "vv-field/1"
IMAGENET = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"


def digest(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def conv(c, n, k=3, stride=1):
    return nn.Sequential(
        nn.Conv2d(c, n, k, stride, k // 2, bias=False), nn.BatchNorm2d(n), nn.SiLU()
    )


class Field(nn.Module):
    """Truncated ResNet-18 with context at strides 32, 16, 8 and a stride 4 head."""

    def __init__(self, names, backbone=None):
        super().__init__()
        from torchvision.models import resnet18

        self.names = tuple(names)
        if (
            not self.names
            or len(set(self.names)) != len(self.names)
            or any(not isinstance(s, str) or not s.strip() for s in self.names)
        ):
            raise ValueError("Expected distinct class names")
        net = resnet18(weights=None)
        if backbone is not None:
            if digest(backbone) != IMAGENET:
                raise ValueError("Unexpected ResNet-18 weights")
            net.load_state_dict(
                torch.load(backbone, map_location="cpu", weights_only=True)
            )
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1)
        self.mid = net.layer2
        self.deep = net.layer3
        self.context = nn.Sequential(
            conv(256, 128, 1), conv(128, 128, stride=2), conv(128, 128)
        )
        self.c16 = nn.Sequential(conv(384, 128, 1), conv(128, 96))
        self.c8 = nn.Sequential(conv(224, 96, 1), conv(96, 96), conv(96, 64))
        self.fine = conv(64, 32, 1)
        self.fuse = nn.Sequential(conv(96, 64, 1), conv(64, 48))
        self.classify = nn.Sequential(conv(48, 48), nn.Conv2d(48, len(names), 1))
        self.localize = nn.Sequential(conv(48, 48), nn.Conv2d(48, 5, 1))
        nn.init.constant_(self.classify[-1].bias, -4.6)
        nn.init.normal_(self.classify[-1].weight, std=0.01)
        nn.init.normal_(self.localize[-1].weight, std=0.01)
        nn.init.zeros_(self.localize[-1].bias)
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255
        )

    def forward(self, rgb):
        def join(a, b):
            return torch.cat((a, F.interpolate(b, scale_factor=2.0, mode="nearest")), 1)

        f4 = self.stem((rgb.float() - self.mean) / self.std)
        f8 = self.mid(f4)
        f16 = self.deep(f8)
        f16 = self.c16(join(f16, self.context(f16)))
        f8 = self.c8(join(f8, f16))
        features = self.fuse(join(self.fine(f4), f8))
        return self.classify(features), self.localize(features)


def labels(data, ignored, side, classes, valid, *, min_axis=2):
    """Nearest center wins a cell. Nearby cells provide extra positive examples."""
    n = side // STRIDE
    target = np.zeros((classes + 6, n, n), np.float32)
    xl, yt, xr, yb = valid
    axis = (np.arange(n) + 0.5) * STRIDE
    target[-1] = ((axis >= xl) & (axis < xr))[None, :] & ((axis >= yt) & (axis < yb))[
        :, None
    ]
    for x1, y1, x2, y2 in ignored:
        if x2 > 0 and y2 > 0:
            target[
                -1,
                max(0, int(y1 // 4)) : int(np.ceil(y2 / 4)),
                max(0, int(x1 // 4)) : int(np.ceil(x2 / 4)),
            ] = 0
    if not len(data):
        return target
    c, x1, y1, x2, y2 = data.T
    x = (x1 + x2) / 8
    y = (y1 + y2) / 8
    w = x2 - x1
    h = y2 - y1
    keep = (x >= 0) & (x < n) & (y >= 0) & (y < n) & (w >= min_axis) & (h >= min_axis)
    if not keep.any():
        return target
    c, x, y, w, h = [v[keep] for v in (c, x, y, w, h)]
    offsets = np.array([-1, 0, 1])
    i = x[:, None].astype(int) + np.tile(offsets, 3)
    j = y[:, None].astype(int) + np.repeat(offsets, 3)
    dx = x[:, None] - i - 0.5
    dy = y[:, None] - j - 0.5
    dist = dx * dx + dy * dy
    ok = (
        (i >= 0)
        & (j >= 0)
        & (i < n)
        & (j < n)
        & (np.abs(dx) <= np.clip(w[:, None] / 10, 0.55, 1.35))
        & (np.abs(dy) <= np.clip(h[:, None] / 10, 0.55, 1.35))
        & (dist <= 1.85)
    )
    a, b = np.nonzero(ok)
    order = np.argsort(dist[a, b], kind="stable")
    a, b = a[order], b[order]
    _, first = np.unique(j[a, b] * n + i[a, b], return_index=True)
    a, b = a[first], b[first]
    u, v = i[a, b], j[a, b]
    target[c[a].astype(int), v, u] = 1
    target[classes:, v, u] = np.stack(
        (
            dx[a, b],
            dy[a, b],
            np.log(w[a] / 32),
            np.log(h[a] / 32),
            np.exp(-dist[a, b] * 0.8),
            np.ones(len(a)),
        )
    )
    return target


def objective(pred, target):
    """Focal classification plus offset/extent, generalized IoU and quality."""
    logits, coords = pred
    binary = target[:, :-6]
    truth, mass, mask = target[:, -6:-2], target[:, -2], target[:, -1]
    normalizer = mass.sum().clamp(min=1)
    signed = torch.where(binary > 0, -logits, logits)
    focal = F.softplus(signed) * signed.sigmoid().square()
    cls = (focal * (mask[:, None] + binary * (mass[:, None] - 1))).sum() / normalizer

    # Compare boxes relative to their common stride-four grid point.
    def corners(t):
        center = t[:, :2] * (4 / 32)
        radius = t[:, 2:4].clamp(-5, 5).exp() * 0.5
        return center - radius, center + radius

    def area(x):
        return x[:, 0] * x[:, 1]

    pl, pr = corners(coords)
    tl, tr = corners(truth)
    inter = area((torch.minimum(pr, tr) - torch.maximum(pl, tl)).clamp(min=0))
    union = (area(pr - pl) + area(tr - tl) - inter).clamp(min=1e-6)
    outer = area(torch.maximum(pr, tr) - torch.minimum(pl, tl)).clamp(min=1e-6)
    iou = inter / union
    giou = iou - (outer - union) / outer
    quality = F.binary_cross_entropy_with_logits(
        coords[:, 4], iou.detach(), reduction="none"
    )
    offset = F.smooth_l1_loss(coords[:, :4], truth, reduction="none", beta=0.25).sum(1)
    reg = ((2 * (1 - giou) + 0.5 * offset + quality) * mass).sum() / normalizer
    return cls + reg


def _architecture(row):
    from . import multi

    constructors = {
        FORMAT: Field,
        multi.FORMAT: multi.Multi,
        multi.WIDE_FORMAT: multi.Wide,
    }
    name = row.get("format")
    if not isinstance(name, str) or name not in constructors:
        raise ValueError("Wrong detector format")
    return constructors[name]


def load_record(path):
    return validate_record(torch.load(Path(path), map_location="cpu", weights_only=True))


def validate_record(row):
    if (
        not isinstance(row, dict)
        or not isinstance(row.get("names"), (list, tuple))
        or not row["names"]
        or any(not isinstance(n, str) or not n or n.strip() != n for n in row["names"])
    ):
        raise ValueError("Invalid VV Field checkpoint")
    _architecture(row)
    if type(row.get("step")) != int or row["step"] < 0:
        raise ValueError("Invalid training step")
    return row


def build(row):
    constructor = _architecture(row)
    model = constructor(row["names"])
    return load_state(model, row.get("state"))


def load_state(model, weights):
    """Validate all checkpoint tensors on the CPU before loading them."""
    expected = model.state_dict()
    if not isinstance(weights, dict) or expected.keys() != weights.keys():
        raise ValueError("Wrong VV Field state keys")
    for k, t in weights.items():
        if (
            not isinstance(t, torch.Tensor)
            or t.layout != torch.strided
            or t.shape != expected[k].shape
            or t.dtype != expected[k].dtype
            or not torch.isfinite(t).all()
        ):
            raise ValueError("Invalid VV Field tensor: " + k)
        if k in ("mean", "std") and not torch.equal(t, expected[k]):
            raise ValueError("Unexpected VV Field input normalization")
        if k.endswith(("running_var", "num_batches_tracked")) and (t < 0).any():
            raise ValueError("Invalid normalization state")
    model.load_state_dict(weights, strict=True)
    return model


def restore(path, device="cpu"):
    row = load_record(path)
    model = build(row)
    return model.eval().to(device), row["step"]
