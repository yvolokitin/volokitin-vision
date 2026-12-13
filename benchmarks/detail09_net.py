"""Pilot 09 single-class detector. All cells and offsets refer to original pixels."""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from volokitin_vision.detectors import Detection
from volokitin_vision.tiling import nms

STRIDE = 4
HALO = 32
CORE = 384
PER_TILE = 100
MAX_BOXES = 500
ANCHOR = (8., 16.)
LIMIT = 2.5


def _block(channels, width, size=3, dilation=1):
    return nn.Sequential(nn.Conv2d(channels, width, size, padding=dilation * (size // 2),
                                   dilation=dilation, bias=False),
                         nn.BatchNorm2d(width), nn.SiLU())


class CenterNet09(nn.Module):
    """Fuse 2x2 subpixel residuals with the same low-pass backbone for both runs.

    Receptive field radius is at most seven stride-4 cells. A single shared
    head emits objectness, center offsets and two log-scale corrections.
    """

    def __init__(self, variant, anchor=ANCHOR):
        super().__init__()
        if variant not in ("base", "detail"):
            raise ValueError("Expected base or detail")
        self.variant = variant
        self.anchor = tuple(anchor)
        self.stem = _block(12, 32)
        self.head = nn.Sequential(_block(32, 32), _block(32, 32, dilation=2),
                                  _block(32, 32), _block(32, 32), nn.Conv2d(32, 5, 1))
        with torch.no_grad():
            self.head[-1].bias.zero_()
            self.head[-1].bias[0] = -4.
        if variant == "detail":
            # Instantiate after shared layers to preserve identical initialization.
            self.residual = nn.Sequential(_block(48, 16, 1), _block(16, 32))

    def forward(self, rgb):
        """NCHW uint8 RGB inputs in multiples of four."""
        pixels = (rgb.float() - 127.5) / 64.
        coarse = F.avg_pool2d(pixels, 2)
        features = self.stem(F.pixel_unshuffle(coarse, 2))
        if self.variant == "detail":
            high = pixels - F.interpolate(coarse, scale_factor=2., mode="nearest")
            features = features + self.residual(F.pixel_unshuffle(high, STRIDE))
        return self.head(features)


def training_anchor(frames):
    """Enlarge the default regression prior only if training labels need more range.

    The largest trained log-size stays at least 0.5 below the tanh ceiling.
    No validation boxes or image metadata participate.
    """
    sizes = [(r-l, b-t) for frame in frames for _, (l, t, r, b) in frame.boxes]
    if not sizes:
        raise ValueError("No person annotations in training frames")
    prior = tuple(max(default, max(widths) / math.exp(LIMIT-.5))
                  for default, widths in zip(ANCHOR, zip(*sizes), strict=True))
    for dims in sizes:
        if any(abs(math.log(a / b)) >= LIMIT for a, b in zip(dims, prior, strict=True)):
            raise ValueError("Training size range exceeds this experiment's output support")
    return prior


def encode(boxes, side, anchor=ANCHOR):
    """Encode centers in the central valid region. Never silently drop a collision."""
    if side % STRIDE or side <= 2 * HALO:
        raise ValueError("Crop too small or not aligned")
    n = side // STRIDE
    margin = HALO // STRIDE
    target = np.zeros((5, n, n), dtype=np.float32)
    reserved = set()
    objects = []
    for l, t, r, b in boxes:
        x, y = (l + r) / (2 * STRIDE), (t + b) / (2 * STRIDE)
        if margin <= x < n - margin and margin <= y < n - margin:
            objects.append((x, y, r-l, b-t))
    # Keep one object at each preferred center, then allocate neighbors
    # to the overflow. Offsets can reach the entire neighboring cell.
    primary = {(int(x), int(y)) for x, y, _, _ in objects}
    for x, y, w, h in sorted(objects):
        i, j = int(x), int(y)
        if (i, j) in reserved:
            choices = [((u+.5-x)**2 + (v+.5-y)**2, u, v)
                       for u in range(max(margin, i-1), min(n-margin, i+2))
                       for v in range(max(margin, j-1), min(n-margin, j+2))
                       if (u, v) not in reserved and (u, v) not in primary]
            if not choices:
                raise ValueError("Too many coincident centers for stride-4 assignment")
            _, i, j = min(choices)
        reserved.add((i, j))
        scales = math.log(w / anchor[0]), math.log(h / anchor[1])
        if max(map(abs, scales)) >= LIMIT:
            raise ValueError("Object outside this small-person experiment's size range")
        target[:, j, i] = 1., x-i-.5, y-j-.5, *scales
    return target


def geometry(raw):
    """Bound center offsets and log-scales identically in training and decoding."""
    return torch.cat((1.5 * (raw[:, :2] / 1.5).tanh(),
                      LIMIT * (raw[:, 2:] / LIMIT).tanh()), dim=1)


def objective(raw, target):
    """Focal classification plus positive-only smooth-L1 localization."""
    m = HALO // STRIDE
    raw, target = [a[:, :, m:-m, m:-m] for a in (raw, target)]
    score, mask = raw[:, 0], target[:, 0]
    sign = 1. - 2. * mask
    classification = F.softplus(sign * score) * (sign * score).sigmoid().square()
    location = F.smooth_l1_loss(geometry(raw[:, 1:]), target[:, 1:], reduction="none", beta=.25)
    return (classification.sum() + (mask * location.sum(1)).sum()) / mask.sum().clamp(min=1.)


def patches(pixels, core=CORE):
    """Yield disjoint center regions, with context from neighbors and edge padding."""
    height, width = pixels.shape[:2]
    for y in range(0, height, core):
        for x in range(0, width, core):
            x0, y0 = max(0, x-HALO), max(0, y-HALO)
            x1, y1 = min(width, x+core+HALO), min(height, y+core+HALO)
            patch = np.full((core+2*HALO, core+2*HALO, 3), 128, dtype=np.uint8)
            u, v = x0-x+HALO, y0-y+HALO
            patch[v:v+y1-y0, u:u+x1-x0] = pixels[y0:y1, x0:x1]
            yield (x, y, x1, y1), patch


def _decode(raw, origins, begin, width, height, anchor=ANCHOR):
    margin = HALO // STRIDE
    logits = raw[:, :, margin:-margin, margin:-margin].flatten(2)
    cols = CORE // STRIDE
    # Mask padded cells before ranking, including on non-multiple source axes.
    cell = torch.arange(cols * cols, device=raw.device)
    size = torch.tensor([[width-x, height-y] for x, y, _, _ in origins], device=raw.device)
    valid = ((cell % cols) * STRIDE < size[:, 0:1]) & ((cell // cols) * STRIDE < size[:, 1:2])
    scores = logits[:, 0].masked_fill(~valid, -torch.inf)
    values, idx = scores.topk(PER_TILE)
    boxes = geometry(logits[:, 1:].gather(2, idx.unsqueeze(1).expand(-1, 4, -1)))
    data = torch.cat([idx[:, None].float(), values[:, None].sigmoid(), boxes], 1)
    for k, (window, rows) in enumerate(zip(origins, data.transpose(1, 2).cpu().tolist(), strict=True)):
        x, y, x1, y1 = window
        observed = max(0, x-HALO), max(0, y-HALO), x1, y1
        for index, score, dx, dy, lw, lh in rows:
            if score <= 0:
                continue
            if not all(map(math.isfinite, (score, dx, dy, lw, lh))):
                raise ValueError("Non-finite model output")
            j, i = divmod(int(index), cols)
            cx, cy = x + STRIDE * (i+.5+dx), y + STRIDE * (j+.5+dy)
            rx, ry = .5 * anchor[0] * math.exp(lw), .5 * anchor[1] * math.exp(lh)
            box = max(0., cx-rx), max(0., cy-ry), min(width, cx+rx), min(height, cy+ry)
            if box[0] < box[2] and box[1] < box[3]:
                yield Detection(1, "person", score, box, begin+k, observed)


@torch.inference_mode()
def predict(model, pixels, batch_size=4):
    """Stream native tiles on device. Retain only ranked boxes for final frame NMS."""
    from itertools import islice

    if model.training or batch_size < 1:
        raise ValueError("Use eval mode and a positive batch size")
    height, width = pixels.shape[:2]
    device = next(model.parameters()).device
    candidates = []
    tiles = patches(pixels)
    begin = 0
    while part := list(islice(tiles, batch_size)):
        origins, arrays = zip(*part)
        batch = torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2).to(device)
        candidates.extend(_decode(model(batch), origins, begin, width, height, model.anchor))
        begin += len(part)
    return nms(candidates, .5)[:MAX_BOXES]
