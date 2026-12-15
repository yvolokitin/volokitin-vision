"""Learn confidence and signed edge corrections from one frame's unsuppressed Field votes."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .field51_head import _check, _iou

WIDTH = 48
# All proposals entering suppression must be on the same confidence scale.
MAX_PROPOSALS = 800
SCALE = 10.0


def inputs(raw, size):
    size = np.asarray(size, np.float32)
    if size.shape != (2,) or not np.isfinite(size).all() or np.any(size <= 0):
        raise ValueError("Invalid image dimensions")
    raw = _check(raw, 7, size)
    score = raw[:, 5] * raw[:, 6]
    order = np.argsort(-score, kind="stable")
    ref = raw[order]
    score = score[order]
    n = len(ref)
    if n > MAX_PROPOSALS:
        raise ValueError("Expected at most 800 proposals from a single COCO frame")
    if not n:
        return ref, np.empty((0, WIDTH), dtype=np.float32)
    d = ref
    wh = np.maximum(d[:, 2:4] - d[:, :2], 0.25)
    span = wh[:, [0, 1, 0, 1]]
    margin = np.column_stack((d[:, :2], size - d[:, 2:4]))
    overlap = _iou(d, ref)
    common = d[:, 4, None] == ref[None, :, 4]
    # Compare leaders to *other* hypotheses, keeping tied rows in their stable order.
    earlier = np.arange(len(ref))[None, :] < np.arange(n)[:, None]
    rival = (overlap**2 * ~common * score).max(axis=1)
    i, j = np.nonzero(common & (overlap >= 0.35))
    ov = overlap[i, j]
    weight = (score[j] * ov) ** 2

    def total(value):
        return np.bincount(i, weights=value, minlength=n)

    def peak(value):
        a = np.zeros(n, dtype=np.float32)
        np.maximum.at(a, i, value)
        return a

    mass = total(weight)
    norm = np.maximum(mass, 1e-14)

    def mean(value):
        return total(value * weight) / norm

    delta = (ref[j, :4] - d[i, :4]) / span[i]
    delta = delta.clip(-1, 1)
    prob, quality = ref[:, 5:7].T
    high = peak(score[j])
    s = score[:n]
    x = np.column_stack(
        (
            s * 3,
            np.log(np.maximum(s, 1e-8)) / 3,
            prob[:n],
            quality[:n],
            np.log2(wh / 64) / 3,
            wh / size,
            margin < 1,
            np.exp(-margin / span),
            (overlap * common * earlier).max(1),
            (overlap * ~common).max(1),
            rival * 3,
            rival / (s + rival + 1e-7),
            high * 3,
            peak(prob[j]),
            peak(quality[j]),
            mean(prob[j]),
            mean(quality[j]),
            mean(ov),
            np.sqrt(np.maximum(0, mean(ov**2) - mean(ov) ** 2)) * 6,
            np.log1p(total(ov >= 0.5)) / 2,
            np.log1p(total(ov >= 0.75)) / 2,
            np.log1p(total(ov >= 0.9)) / 2,
            np.log1p(mass / np.maximum(high**2, 1e-14)) / 2,
            s / np.maximum(high, 1e-7),
            *[mean(x) * SCALE for x in delta.T],
            *[mean(abs(x)) * SCALE for x in delta.T],
            *[mean(x * (ov > 0.7)) * SCALE for x in delta.T],
            *[mean(x * (quality[j] >= quality[i])) * SCALE for x in delta.T],
        )
    ).astype(np.float32)
    if x.shape != (n, WIDTH) or not np.isfinite(x).all():
        raise ValueError(f"Bad vote feature tensor {x.shape}")
    return ref, x


def labels(d, annotations, category_ids):
    """Same-class IoU at ten thresholds, before removal of duplicates.

    The regressor receives a target only if a regular object matches at IoU
    >= 0.4. A crowd covering >= 50% of an otherwise unmatched box masks it.
    """
    result = np.zeros((len(d), 6), np.float32)
    if not len(d) or not annotations:
        return result
    gt = np.array([a["bbox"] for a in annotations], np.float64)
    gt[:, 2:] += gt[:, :2]
    crowd = np.array([bool(a.get("iscrowd", 0)) for a in annotations])
    classes = np.array([a["category_id"] for a in annotations])
    same = np.asarray(category_ids)[d[:, 4].astype(int), None] == classes[None]
    wh = d[:, 2:4] - d[:, :2]
    lo = np.maximum(d[:, None, :2], gt[None, :, :2])
    hi = np.minimum(d[:, None, 2:4], gt[None, :, 2:])
    inter = np.maximum(0, hi - lo).prod(2) * same
    area = wh.prod(1)[:, None]
    union = area + (gt[:, 2:4] - gt[:, :2]).prod(1)[None] - inter
    overlap = inter / np.maximum(np.where(crowd, area, union), 1e-12)
    ignore = overlap[:, crowd].max(1, initial=0) >= 0.5
    iou = np.where(crowd, 0, overlap)
    best = iou.max(1)
    result[:, 0] = (best[:, None] >= np.linspace(0.5, 0.95, 10)).mean(1)
    result[ignore & (best < 0.5), 0] = -1
    result[:, 1] = (best >= 0.4) * best
    delta = (gt[iou.argmax(1)] - d[:, :4]) / np.maximum(wh[:, [0, 1, 0, 1]], 0.25)
    result[:, 2:] = np.clip(delta, -0.3, 0.3) * SCALE
    return result


class VoteHead(nn.Module):
    """One shared embedding and separate confidence and box outputs."""

    def __init__(self):
        super().__init__()
        self.classes = nn.Embedding(80, 8)
        self.layers = nn.Sequential(
            nn.Linear(WIDTH + 8, 96),
            nn.SiLU(),
            nn.Linear(96, 64),
            nn.SiLU(),
            nn.Linear(64, 5),
        )
        nn.init.normal_(self.classes.weight, std=0.1)
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, x, categories):
        return self.layers(torch.cat([x, self.classes(categories)], 1))


def objective(delta, confidence, y):
    valid, weight = (y[:, 0] >= 0).float(), y[:, 1]
    z = torch.logit(confidence, eps=1e-7) + delta[:, 0]
    cost = F.binary_cross_entropy_with_logits(z, y[:, 0].clamp_min(0), reduction="none")
    reg = F.smooth_l1_loss(delta[:, 1:], y[:, 2:], beta=0.35, reduction="none").mean(1)
    return (cost * valid).sum() / valid.sum().clamp_min(1) + 0.15 * (
        reg * weight * valid
    ).sum() / (weight * valid).sum().clamp_min(1)


@torch.inference_mode()
def variants(head, raw, size):
    """Apply corrections to every proposal before ranking and voting."""
    ref, x = inputs(raw, size)
    n = len(x)
    if not n:
        return dict.fromkeys(("scores", "geometry", "joint"), ref)
    d = ref
    change = head(torch.from_numpy(x), torch.from_numpy(d[:, 4]).long())
    if not torch.isfinite(change).all():
        raise ValueError("Nonfinite vote correction")
    # Keep probability and quality in range. The existing decoder multiplies them.
    calibrated = ref.copy()
    p = torch.from_numpy(d[:, 5] * d[:, 6])
    calibrated[:, 5] = (torch.logit(p, eps=1e-7) + change[:, 0]).sigmoid().numpy()
    calibrated[:, 6] = 1
    wh = d[:, 2:4] - d[:, :2]
    moved = (
        d[:, :4] + (change[:, 1:].numpy() / SCALE).clip(-0.3, 0.3) * wh[:, [0, 1, 0, 1]]
    )
    moved = np.clip(moved, 0, np.array([*size, *size], np.float32))
    valid = (moved[:, 2:] > moved[:, :2]).all(1)
    geometry, joint = ref.copy(), calibrated.copy()
    for arm in (geometry, joint):
        arm[:, :4] = np.where(valid[:, None], moved, d[:, :4])
    return {"scores": calibrated, "geometry": geometry, "joint": joint}
