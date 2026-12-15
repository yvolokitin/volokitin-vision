"""VV Field training ablations. Nothing here runs at inference time."""

from __future__ import annotations

import math
import random
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from volokitin_vision.detectors.field import multi

from . import field32_all

# base = the published recipe. Each name identifies one fixed intervention
# or an explicitly combined variant. Scale tests Mosaic without a loss change.
EXPANDED = frozenset(("support", "dynamic", "vfl", "fusion"))
EQUAL = frozenset(("object", "tiny", "dynamic", "vfl", "fusion"))
SMALL = frozenset(("tiny", "fusion"))
DYNAMIC = frozenset(("dynamic", "vfl", "fusion"))
MOSAIC = frozenset(("scale", "fusion"))
OFFSETS = np.mgrid[-2:3, -2:3].reshape(2, -1)


def expanded(boxes, ignored, side, classes, valid):
    """Preserve every legacy match and offer its neighbors to the assigner.

    New candidates can extend to a second ring or to a neighboring level.
    A cell can describe only one object. Keep legacy owners first, then use
    distance in cell units with a penalty outside the original size band.
    """
    steps, bands = multi.Wide.steps, multi.Wide.bands
    result = multi.targets(
        boxes, ignored, side, classes, valid, steps=steps, bands=bands, compact=True
    )
    label, left, top, right, bottom = boxes.T
    w, h = right - left, bottom - top
    x, y = (left + right) * 0.5, (top + bottom) * 0.5
    scale = np.sqrt(np.maximum(0, w * h))
    a, b, c, d = valid
    usable = (w >= 2) & (h >= 2) & (x >= a) & (y >= b) & (x < c) & (y < d)
    start = 0
    for stride, (lo, hi) in zip(steps, bands, strict=True):
        n = side // stride
        level = result[:, start : start + n * n]
        start += n * n
        ids = np.flatnonzero(usable & (scale >= lo * 0.7) & (scale < hi * 1.4))
        if not len(ids):
            continue
        cx, cy = x[ids, None] / stride, y[ids, None] / stride
        i = cx.astype(np.int32) + OFFSETS[1]
        j = cy.astype(np.int32) + OFFSETS[0]
        dx, dy = cx - i - 0.5, cy - j - 0.5
        dist = dx * dx + dy * dy
        allowed = (i >= 0) & (j >= 0) & (i < n) & (j < n) & (dist <= 6.25)
        allowed &= np.abs(dx) <= np.clip(w[ids, None] / (2 * stride), 0.8, 2.5)
        allowed &= np.abs(dy) <= np.clip(h[ids, None] / (2 * stride), 0.8, 2.5)
        near = level[7].astype(bool) & (level[6] == 0)
        allowed &= near[(j * n + i).clip(0, n * n - 1)]
        obj, cell = np.nonzero(allowed)
        ind = ids[obj]
        penalty = ((scale[ind] < lo) | (scale[ind] >= hi)).astype(np.float32)
        cost = dist[obj, cell] + 1.5 * penalty
        index = j[obj, cell] * n + i[obj, cell]
        order = np.argsort(cost, kind="stable")
        _, first = np.unique(index[order], return_index=True)
        chosen = order[first]
        row, col, s = obj[chosen], cell[chosen], ind[chosen]
        level[:7, index[chosen]] = np.stack(
            (
                label[s],
                s + 1,
                dx[row, col],
                dy[row, col],
                np.log(w[s] / (stride * 6)),
                np.log(h[s] / (stride * 6)),
                np.exp(-0.45 * cost[chosen]),
            )
        )
    return result


def encoder(model, variant):
    if not isinstance(model, multi.Wide):
        raise TypeError("Field Next requires a four-level Wide detector")
    return expanded if variant in EXPANDED else multi.encoder(model, compact=True)


@torch.no_grad()
def assign(mass, instance, quality, confidence, variant, size=None):
    """Compute detached per-instance assignment weights across all four grids."""
    if variant not in EQUAL:
        return multi.redistribute(mass, instance, quality, confidence, 0.65)
    cell = torch.arange(mass.shape[1], device=mass.device)
    idx = torch.where(mass > 0, instance, cell)

    def totals(v):
        bins = v.new_zeros((len(v), v.shape[1] + 1))
        return bins.scatter_add_(1, idx, v).gather(1, idx).clamp(min=1e-12)

    aligned = mass * quality.clamp(min=0.05).pow(4) * confidence.clamp(min=0.01).sqrt()
    if variant in DYNAMIC:
        # Keep at least the best cell of each represented object, no matter
        # how weak its initial prediction. Remove poor alternatives entirely.
        bins = mass.new_zeros((len(mass), mass.shape[1] + 1))
        best = bins.scatter_reduce_(1, idx, aligned, reduce="amax").gather(1, idx)
        keep = aligned >= 0.15 * best
        aligned = aligned * keep
        mass = mass * keep
    # Each object contributes four units (about the legacy mass of one
    # standard center disk), regardless of scale overlap or cell count.
    total = 4.0
    if variant in SMALL:
        total = 4.0 + 2.0 * (1.0 - size / 64).clamp(0, 1)
    return (mass / totals(mass)).lerp(aligned / totals(aligned), 0.65) * total


def loss(outputs, target, variant):
    if variant in ("base", "scale"):
        return multi.loss(outputs, target, 1.0, compact=True, rank_mix=0.65)
    if variant not in EXPANDED | EQUAL:
        raise ValueError("Unknown Field Next ablation")
    scores, boxes = [
        torch.cat([x.flatten(2) for x in level], 2).float() for level in zip(*outputs)
    ]
    n, _, cells = scores.shape
    if target.shape != (n, 8, cells) or len(outputs) != 4:
        raise ValueError("Expected compact Field Wide targets")
    cls = target[:, 0:1].long()
    instance = target[:, 1].long()
    truth, prior, mask = target[:, 2:6], target[:, 6], target[:, 7]
    logit = scores.gather(1, cls).squeeze(1)
    prob = logit.sigmoid()
    pred = boxes[:, :4]

    def edges(z):
        wh = z[:, 2:4].clamp(-5, 5).exp() * 3
        return z[:, :2] - wh, z[:, :2] + wh

    def area(t):
        return t[:, 0] * t[:, 1]

    l, r = edges(pred)
    a, b = edges(truth)
    inter = area((torch.minimum(r, b) - torch.maximum(l, a)).clamp(min=0))
    union = (area(r - l) + area(b - a) - inter).clamp(min=1e-6)
    outer = area(torch.maximum(r, b) - torch.minimum(l, a)).clamp(min=1e-6)
    iou = inter / union
    giou = iou - (outer - union) / outer
    quality = iou.detach().clamp(0, 1)
    size = None
    if variant in SMALL:
        step = torch.cat(
            [
                prior.new_full((z[0].shape[-2] * z[0].shape[-1],), s)
                for z, s in zip(outputs, multi.Wide.steps, strict=True)
            ]
        )
        size = area(b - a).clamp(min=0).sqrt() * step
    mass = assign(prior, instance, quality, prob, variant, size)
    # Unselected alternatives are neither positives nor negative examples for
    # the candidate's class. Unrelated classes keep their background penalty.
    bg = F.softplus(scores) * scores.sigmoid().square()
    other = bg.sum(1) - bg.gather(1, cls).squeeze(1) * (prior > 0)
    if variant in ("vfl", "fusion"):
        soft = quality.clamp(min=0.05)
        weight = soft
    else:
        soft = 0.2 + 0.8 * quality
        weight = (prob - soft).square() + 0.1
    ce = F.binary_cross_entropy_with_logits(logit, soft, reduction="none")
    q = F.binary_cross_entropy_with_logits(boxes[:, 4], quality, reduction="none")
    offset = F.smooth_l1_loss(pred, truth, reduction="none", beta=0.25).sum(1)
    per_cell = ce * weight + 2 * (1 - giou) + 0.5 * offset + q
    return (other * mask + mass * per_cell).sum() / mass.sum().clamp(min=1)


def mosaic(frames, side, rng, encode):
    """Compose four disjoint views, clipping labels and ignores per view."""
    x, y = (rng.randint(side // 3, 2 * side // 3) for _ in range(2))
    bounds = [(0, 0, x, y), (x, 0, side, y), (0, y, x, side), (x, y, side, side)]
    image = Image.new("RGB", (side, side))
    boxes, ignores = [], []
    for frame, rect in zip(frames, bounds, strict=True):
        l, t, r, b = rect
        with Image.open(frame.path) as raw:
            rgb = raw.convert("RGB")
        w, h = rgb.size
        # Fill the rectangle. Avoid letting pixels bleed into adjacent slots.
        scale = max((r - l) / w, (b - t) / h) * rng.uniform(1, 1.18)
        nw, nh = math.ceil(w * scale), math.ceil(h * scale)
        ox, oy = rng.randint(0, nw - (r - l)), rng.randint(0, nh - (b - t))
        region = (
            ox * w / nw,
            oy * h / nh,
            (ox + r - l) * w / nw,
            (oy + b - t) * h / nh,
        )
        patch = rgb.resize((r - l, b - t), Image.Resampling.BILINEAR, box=region)
        flip = rng.random() < 0.5
        if flip:
            patch = patch.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        image.paste(patch, (l, t))

        def move(z, sx=nw / w, sy=nh / h, dx=l - ox, dy=t - oy, flip=flip, axis=l + r):
            v = np.asarray(z, np.float32).reshape(-1, 4).copy()
            v *= [sx, sy, sx, sy]
            v += [dx, dy, dx, dy]
            if flip:
                v[:, [0, 2]] = axis - v[:, [2, 0]]
            return v

        rows = np.asarray([(k - 1, *xy) for k, xy in frame.boxes], np.float32).reshape(
            -1, 5
        )
        rows[:, 1:] = move(rows[:, 1:])
        keep, skip = field32_all.visible_targets(rows, move(frame.ignored), rect)
        boxes.append(keep)
        ignores.append(skip)
    # Encode only after concatenation so an instance ID cannot be reused
    # by objects from different source images, even for repeated sources.
    y = encode(
        np.concatenate(boxes), np.concatenate(ignores), side, 80, (0, 0, side, side)
    )
    return np.asarray(image), y


def batches(args, groups, encode, start):
    """Same 8+2 base draws as COCO Lab. Mosaic adds 3 donors to 4 images."""
    if args.variant not in MOSAIC:
        yield from field32_all.batches(args, groups, encode, start)
        return
    frames = groups["coco80"]
    by_category = defaultdict(list)
    for f in frames:
        for cls in sorted({k for k, _ in f.boxes}):
            by_category[cls].append(f)
    choices = list(by_category.values())

    def make(step, subset):
        rng = random.Random(args.seed * 1000000000 + step)
        sample = subset + [rng.choice(rng.choice(choices)) for _ in range(2)]
        if step >= args.steps - args.finish:
            return [
                field32_all.augment(f, args.side, rng, encode, policy="finish")
                for f in sample
            ]
        out = []
        for i, f in enumerate(sample):
            if step < args.steps * 0.75 and (i + step) % 5 < 2:
                four = [f] + rng.choices(frames, k=3)
                rng.shuffle(four)
                out.append(mosaic(four, args.side, rng, encode))
            else:
                policy = "whole" if (i + step) % 2 else "visible"
                out.append(
                    field32_all.augment(f, args.side, rng, encode, policy=policy)
                )
        return out

    def order():
        epoch, at = divmod(start * 8, len(frames))
        while True:
            items = list(frames)
            random.Random(args.seed * 10000000 + epoch).shuffle(items)
            yield from items[at:]
            epoch += 1
            at = 0

    source = order()
    with ThreadPoolExecutor(args.workers) as pool:
        q = deque()
        for i in range(start, args.steps):
            q.append(pool.submit(make, i, [next(source) for _ in range(8)]))
            if len(q) >= args.workers + 1:
                yield q.popleft().result()
        while q:
            yield q.popleft().result()
