"""Dense coverage for tiny objects, sparse supervision of the four distances."""

from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F

from .model import K, S

MAX_BOXES = 256


def assign(y, side):
    """Match central lattice points on up to two adjacent levels.
    Returns a flat valid mask and sparse point, class, label, prior, ltrb rows.
    """
    if side % 32 or y.shape != (MAX_BOXES + 1, 6):
        raise ValueError("Expected a multiple of 32 and a padded Field annotation matrix")
    gt = y[1:][y[1:, 5] == 1]
    ignore = y[1:][y[1:, 5] == 2]
    x0, y0, x1, y1 = y[0, 1:5]
    boxes = gt[:, 1:5]
    wh = boxes[:, 2:] - boxes[:, :2]
    if len(wh) and (wh <= 0).any():
        raise ValueError("Degenerate annotation")
    mid = (boxes[:, 2:] + boxes[:, :2]) * 0.5
    scale = wh.prod(1) ** 0.5 * 0.55 + wh.max(1) * 0.45
    out = []
    valid = []
    start = 0
    for level, s in enumerate(S):
        n = side // s
        coord = (np.arange(n) + 0.5) * s
        inside = ((coord >= x0) & (coord < x1))[None, :] & ((coord >= y0) & (coord < y1))[:, None]
        mask = inside.copy()
        for xl, yt, xr, yb in ignore[:, 1:5]:
            mask &= ~(
                ((coord >= xl) & (coord < xr))[None, :] & ((coord >= yt) & (coord < yb))[:, None]
            )
        eligible = (
            ((scale >= s * 3.1) | (level == 0))
            & ((scale < s * 10.0) | (level == 3))
            & ((wh.max(1) <= s * 26) | (level == 3))
        )
        obj = np.flatnonzero(eligible)
        if len(obj):
            offset = np.arange(-1, 2)
            center = mid[obj] / s
            x = center[:, 0, None].astype(int) + np.tile(offset, 3)
            z = center[:, 1, None].astype(int) + np.repeat(offset, 3)
            dist = (x + 0.5 - center[:, 0, None]) ** 2 + (z + 0.5 - center[:, 1, None]) ** 2
            fits = (x >= 0) & (z >= 0) & (x < n) & (z < n) & (dist < 2.5)
            fits &= inside[z.clip(0, n - 1), x.clip(0, n - 1)]
            pt = np.stack([x + 0.5, z + 0.5], -1)
            d = np.concatenate((pt - boxes[obj, None, :2] / s, boxes[obj, None, 2:] / s - pt), -1)
            fits &= d.min(-1) >= -0.98
            # If nothing is centred on a very narrow visible strip there is no valid cell.
            i, j = np.nonzero(fits)
            idx = z[i, j] * n + x[i, j]
            priority = dist[i, j] + 0.025 * np.log1p(scale[obj[i]] / s)
            order = np.argsort(priority, kind="stable")
            keep = order[np.unique(idx[order], return_index=True)[1]]
            i, j = i[keep], j[keep]
            obj = obj[i]
            mask[z[i, j], x[i, j]] = True
            ratio = (scale[obj] / (6 * s)).clip(0.15, 6.0)
            quality = np.exp(-dist[i, j] * 0.58 - 0.7 * np.abs(np.log(ratio)))
            out.append(np.column_stack([idx[keep] + start, gt[obj, 0], obj, quality, d[i, j]]))
        valid.append(mask.ravel())
        start += n * n
    pos = np.concatenate(out, 0) if out else np.empty((0, 8))
    return np.concatenate(valid), pos.astype("f")


def batch(parts, device):
    pixels, targets = zip(*parts, strict=True)
    mask, pos = zip(*(assign(t, len(pixels[0])) for t in targets), strict=True)
    size = max(32, ((max(map(len, pos)) + 31) // 32) * 32)
    rows = np.zeros((len(pos), size, 8), "f")
    for i, p in enumerate(pos):
        rows[i, : len(p)] = p
    return (
        torch.from_numpy(np.stack(pixels)).to(device).permute(0, 3, 1, 2),
        torch.from_numpy(np.stack(mask)).to(device),
        torch.from_numpy(rows).to(device),
    )


def geometry(a, b):
    def area(x):
        wh = (x[..., :2] + x[..., 2:]).clamp_min(0.0)
        return wh[..., 0] * wh[..., 1]

    inter = area(torch.minimum(a, b))
    union = (area(a) + area(b) - inter).clamp_min(0.0001)
    iou = (inter / union).clamp(0, 1)
    border = area(torch.maximum(a, b))
    giou = iou - 1 + union / border.clamp_min(0.0001)
    return iou, giou


def flat(outputs):
    return [
        torch.cat([a.flatten(2).transpose(1, 2) for a in levels], dim=1)
        for levels in zip(*outputs, strict=True)
    ]


def project(logits):
    return (
        logits.float().softmax(-1)
        * (torch.arange(K, device=logits.device, dtype=torch.float32) - 1)
    ).sum(-1)


def loss(outputs, mask, rows, progress=1.0):
    raw, boxes = flat(outputs)
    logits = raw.float()
    B, _N, C = logits.shape
    cell, cls, obj = rows[:, :, :3].long().unbind(-1)
    mass, truth = rows[:, :, 3], rows[:, :, 4:]
    selected = cell * C + cls
    z = logits.reshape(B, -1).gather(1, selected)
    geom = boxes.gather(1, cell[..., None].expand(-1, -1, 4 * K)).float().reshape(B, -1, 4, K)
    dist = project(geom)
    iou, giou = geometry(dist, truth)
    rel = mass * (0.20 + 0.80 * iou.detach()).pow(3) * (0.2 + 0.8 * z.sigmoid().detach()).sqrt()

    def by_obj(x):
        return x.new_zeros(B, MAX_BOXES + 1).scatter_add_(1, obj, x).gather(1, obj)

    align = rel / by_obj(rel).clamp_min(1e-8)
    base = mass / by_obj(mass).clamp_min(1e-8)
    weight = base.lerp(align, 0.75 * progress) * 4.0
    norm = weight.sum().clamp_min(4.0)
    # Each positive replaces exactly one term from the dense negative sum.
    p = logits.sigmoid()
    negatives = F.softplus(logits) * p.square()
    neg = (negatives.sum(-1) * mask).sum() - (
        negatives.reshape(B, -1).gather(1, selected) * (mass > 0)
    ).sum()
    soft = (0.75 - 0.55 * progress) + (0.2 + 0.6 * progress) * iou.detach()
    rank = F.binary_cross_entropy_with_logits(z, soft, reduction="none")
    classification = (0.75 * neg + (rank * weight).sum()) / norm
    target = (truth + 1.0).clamp(0, K - 1.0)
    lo = target.floor().long()
    hi = (lo + 1).clamp(max=K - 1)
    logp = geom.log_softmax(-1)
    costs = [-logp.gather(-1, i[..., None]).squeeze(-1) for i in (lo, hi)]
    dfl = costs[0].lerp(costs[1], target - lo.float()).mean(-1)
    regression = ((2.5 * (1 - giou) + 0.5 * dfl) * weight).sum() / norm
    return classification + regression, torch.stack(
        (
            classification.detach(),
            regression.detach(),
            (iou.detach() * weight).sum() / norm,
        )
    )


@torch.no_grad()
def decode(outputs, sizes, limit=800):
    raw, box = flat(outputs)
    b, n, c = raw.shape
    centers = []
    strides = []
    for step, (scores, _) in zip(S, outputs, strict=True):
        h, w = scores.shape[2:]
        a = torch.arange(h * w, device=raw.device)
        centers.append(torch.stack([a % w, a // w], 1).float().add(0.5) * step)
        strides.append(a.new_full((h * w,), step, dtype=torch.float32))
    centers = torch.cat(centers)
    strides = torch.cat(strides)
    valid = (centers[None] < centers.new_tensor(sizes)[:, None, :]).all(-1)
    scores, idx = raw.masked_fill(~valid[:, :, None], -100.0).flatten(1).topk(min(limit, n * c))
    cell = idx // c
    geo = box.gather(1, cell[..., None].expand(-1, -1, 4 * K)).reshape(b, -1, 4, K)
    d = project(geo) * strides[cell][..., None]
    xy = centers[cell]
    corners = torch.cat([xy - d[:, :, :2], xy + d[:, :, 2:]], -1).clamp_min(0)
    corners = torch.minimum(corners, centers.new_tensor(sizes).repeat(1, 2)[:, None])
    good = (corners[:, :, 2:] > corners[:, :, :2]).all(-1)
    scores = scores.masked_fill(~good, -float("inf"))
    return torch.cat([corners, (idx % c).unsqueeze(-1), scores.sigmoid().unsqueeze(-1)], -1)
