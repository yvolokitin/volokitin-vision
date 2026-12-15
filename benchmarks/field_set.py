"""One learned representative per object from unsuppressed VV Field proposals.

All candidates exchange support and competition signals before a single
ranking. No iterative removal, IoU cutoff or score threshold is used at
inference time. Training uses a single owner per instance, instead of
crediting different duplicates at different IoUs.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .field51_head import _check, _iou

LIMIT = 800
WIDTH = 48


def inputs(raw, size):
    """Sort by the parent score; describe each hypothesis and its strongest rivals."""
    size = np.asarray(size, np.float32)
    if size.shape != (2,) or not np.isfinite(size).all() or np.any(size <= 0):
        raise ValueError("Invalid image dimensions")
    p = _check(raw, 7, size)
    n = len(p)
    if n > LIMIT:
        raise ValueError("Expected one native frame")
    if n == 0:
        return p, p[:, :4], np.empty((0, WIDTH), np.float32)
    joint = p[:, 5] * p[:, 6]
    order = np.argsort(-joint, kind="stable")
    p = p[order]
    score = joint[order]
    wh = np.maximum(p[:, 2:4] - p[:, :2], 0.25)
    span = wh[:, [0, 1, 0, 1]]
    margin = np.column_stack((p[:, :2], size - p[:, 2:4]))
    overlap = _iou(p, p)
    cls, prob, quality = p[:, 4:7].T
    same = cls[:, None] == cls
    other = overlap * ~same
    rival = (other**2 * score).max(1)
    different = other.max(1)
    del other
    overlap *= same
    # Soft edge consensus is computed for every node, including singletons.
    # Nothing is discarded. The pool arm uses these coordinates at inference.
    kernel = overlap**8
    kernel /= kernel + np.float32(0.6**8)
    kernel *= score**3
    mass = kernel.sum(1)
    kernel /= np.maximum(mass[:, None], 1e-30)
    boxes = kernel @ p[:, :4]
    valid = (mass > 1e-24) & (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    boxes = np.where(valid[:, None], boxes, p[:, :4])
    boxes = np.clip(boxes, 0, np.tile(size, 2))
    average = kernel @ p[:, 5:7]
    mean = (kernel * overlap).sum(1)
    dev = np.sqrt(np.maximum(0, (kernel * overlap**2).sum(1) - mean**2))
    support = (overlap**3).sum(1)
    peak = (overlap**2 * score).max(1)
    # Messages from the highest-overlap earlier competitor and the earlier
    # competitor with the strongest support outside its own competition.
    ids = np.arange(n)
    earlier = overlap * (ids[:, None] > ids)
    nearest = earlier.argmax(1)
    prev = earlier[ids, nearest]
    leadership = (score + 0.005) / (0.005 + peak) / (1 + (prev / 0.52) ** 8)
    prominent = (earlier * leadership).argmax(1)

    def relation(j):
        o = earlier[ids, j]
        gap = np.log((score[j] + 1e-7) / (score + 1e-7)).clip(0, 8)
        return (
            np.column_stack(
                (
                    o * 3,
                    o**2 * 3,
                    (o - 0.5) * 8,
                    prev[j] * 2,
                    quality[j] - quality,
                    gap / 2,
                    score[j] * 3,
                    leadership[j] * 2,
                    np.abs(
                        (p[j, :2] + p[j, 2:4] - p[:, :2] - p[:, 2:4]) / (2 * wh)
                    ).clip(0, 1)
                    * 4,
                )
            )
            * (o > 0)[:, None]
        )

    x = np.column_stack(
        (
            score * 3,
            np.log(np.maximum(score, 1e-8)) / 3,
            prob,
            quality,
            np.log2(wh / 64) / 3,
            wh / size,
            margin < 1,
            different,
            rival * 3,
            rival / (score + rival + 1e-7),
            np.log1p(support) / 2,
            peak * 3,
            score / (peak + 1e-7),
            average,
            mean,
            dev * 6,
            np.log1p(mass / np.maximum(peak**3, 1e-14)) / 2,
            leadership,
            (boxes - p[:, :4]) / span * 8,
            relation(nearest),
            relation(prominent),
        )
    ).astype(np.float32)
    if x.shape != (n, WIDTH) or not np.isfinite(x).all():
        raise ValueError(f"Bad competition features {x.shape}")
    return p, boxes, x


def ownership(rows, boxes, annotations, categories):
    """Greedy in the initial rank, at most one owner across all ten IoUs."""
    target = np.zeros(len(rows), np.float32)
    if not annotations or not len(rows):
        return target
    gt = np.asarray([r["bbox"] for r in annotations], np.float64)
    gt[:, 2:] += gt[:, :2]
    labels = np.array([r["category_id"] for r in annotations])
    same = np.asarray(categories)[rows[:, 4].astype(int), None] == labels
    crowd = np.array([bool(r.get("iscrowd", 0)) for r in annotations])
    lo = np.maximum(boxes[:, None, :2], gt[:, :2])
    hi = np.minimum(boxes[:, None, 2:4], gt[:, 2:4])
    inter = np.maximum(hi - lo, 0).prod(-1) * same
    area = (boxes[:, 2:4] - boxes[:, :2]).astype(np.float64).prod(-1, keepdims=True)
    union = area + (gt[:, 2:4] - gt[:, :2]).prod(1) - inter
    ov = inter / np.maximum(np.where(crowd, area, union), 1e-12)
    target[ov[:, crowd].max(1, initial=0) >= 0.5] = -1
    ov[:, crowd] = 0
    for i in np.flatnonzero(ov.max(1) >= 0.5):
        j = ov[i].argmax()
        if ov[i, j] >= 0.5:
            target[i] = (
                np.searchsorted(np.linspace(0.5, 0.95, 10), ov[i, j], side="right")
                * 0.1
            )
            ov[:, j] = 0
    return target


class SetHead(nn.Module):
    """Shared interaction model with two owner and two localization outputs."""

    def __init__(self):
        super().__init__()
        self.labels = nn.Embedding(80, 8)
        self.competition = nn.Sequential(nn.Linear(10, 16), nn.SiLU(), nn.Linear(16, 8))
        self.mix = nn.Sequential(
            nn.Linear(WIDTH - 20 + 8 + 16, 64),
            nn.SiLU(),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, 4),
        )
        nn.init.normal_(self.labels.weight, std=0.10)
        nn.init.zeros_(self.mix[-1].weight)
        nn.init.zeros_(self.mix[-1].bias)

    def forward(self, x, labels, scores):
        signal = self.competition(x[:, -20:].reshape(-1, 2, 10)).flatten(1)
        features = torch.cat((x[:, :-20], self.labels(labels), signal), 1)
        keep, quality = self.mix(features).chunk(2, 1)
        return keep + torch.logit(scores[:, None], eps=1e-7), quality


def objective(pred, target):
    keep, quality = pred
    valid = target >= 0
    active = target > 0
    ce = F.binary_cross_entropy_with_logits
    owners = ce(keep, active.float(), reduction="none")
    value = ce(quality, target.clamp_min(0), reduction="none")
    return (owners * valid + value * active).sum() / valid.sum().clamp_min(1)


@torch.inference_mode()
def _scores(model, raw, size):
    p, pooled, x = inputs(raw, size)
    scores = p[:, 5] * p[:, 6]
    keep, q = model(
        torch.from_numpy(x), torch.from_numpy(p[:, 4]).long(), torch.from_numpy(scores)
    )
    learned = (keep.sigmoid() * q.sigmoid()).numpy()
    if not np.isfinite(learned).all():
        raise ValueError("Nonfinite set ranking")
    return p, pooled, scores, learned


def rank(model, raw, size):
    """Deploy the fixed rank arm. Keep each candidate's original geometry."""
    p, _, _, learned = _scores(model, raw, size)
    ids = np.argsort(-learned[:, 0], kind="stable")[:100]
    return np.column_stack((p[ids, :5], learned[ids, 0]))


def variants(model, raw, size):
    p, pooled, scores, learned = _scores(model, raw, size)
    result = {}
    for name, b, s in (
        ("raw", p[:, :4], scores),
        ("rank", p[:, :4], learned[:, 0]),
        ("pool", pooled, learned[:, 1]),
    ):
        ids = np.argsort(-s, kind="stable")[:100]
        result[name] = np.column_stack((b[ids], p[ids, 4], s[ids]))
    return result
