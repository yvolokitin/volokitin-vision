"""Learn a residual confidence correction from a frozen COCO detector's box votes.

Each output row has the same box and class as its input. All features use the
same image and original pixel coordinates. No annotations or extra views enter
the inference path.
"""

import numpy as np
import torch
from torch import nn


def _check(rows, width, size):
    a = np.asarray(rows, dtype=np.float32)
    if a.ndim != 2 or a.shape[1] != width or not np.isfinite(a).all():
        raise ValueError(f"Expected a finite N x {width} array")
    cls = a[:, 4]
    if (
        np.any(a[:, :2] < 0)
        or np.any(a[:, 2:4] <= a[:, :2])
        or np.any(a[:, 2:4] > size + 1e-5 * size)
        or np.any((cls < 0) | (cls >= 80) | (cls != np.floor(cls)))
        or np.any((a[:, 5:] < 0) | (a[:, 5:] > 1))
    ):
        raise ValueError("Invalid pixel box, class index or probability")
    return a


def _iou(a, b):
    """Only materialize candidate-by-reference arrays, never a reference square."""
    x1, y1, x2, y2 = a[:, :4].T[:, :, None]
    l, t, r, bottom = b[:, :4].T
    inter = np.maximum(0, np.minimum(x2, r) - np.maximum(x1, l))
    inter *= np.maximum(0, np.minimum(y2, bottom) - np.maximum(y1, t))
    area = (x2 - x1) * (y2 - y1) + (r - l) * (bottom - t)
    return inter / np.maximum(area - inter, 1e-12)


WIDTH = 36


def features(d, ref, size):
    """Use refined [xyxy, class, score] and pre-NMS [xyxy, class, prob, IoU].

    `size` is (width, height). Scores use class probability times predicted
    IoU. Aggregate sparse same-class support separately from other classes.
    """
    size = np.asarray(size, dtype=np.float32)
    if size.shape != (2,) or not np.isfinite(size).all() or np.any(size <= 0):
        raise ValueError("Expected a positive image size")
    d = _check(d, 6, size)
    ref = _check(ref, 7, size)
    n = len(d)
    if not n:
        return np.empty((0, WIDTH), dtype=np.float32)

    wh = d[:, 2:4] - d[:, :2]
    score = d[:, 5]
    margin = np.minimum(d[:, :2], size - d[:, 2:4])
    log_wh = np.log2(np.maximum(wh, 0.25) / 64)
    # A stronger retained neighbour can be a duplicate ignored by hard NMS.
    stronger = score[None] > score[:, None]
    peer_iou = _iou(d, d)
    same = d[:, 4, None] == d[None, :, 4]
    stronger_same = (peer_iou * (stronger & same)).max(1)
    stronger_other = (peer_iou * (stronger & ~same)).max(1)

    overlap = _iou(d, ref)
    common = d[:, 4, None] == ref[None, :, 4]
    prob, quality = ref[:, 5:7].T
    joint = prob * quality
    rivals = overlap * ~common
    rival_score = (rivals**2 * joint).max(1, initial=0)
    # Consider a wide neighbourhood for dispersion and tighter ones for
    # vote counts. Weight by score squared so weak singletons stay visible.
    i, j = np.nonzero(common & (overlap >= 0.4))
    ov = overlap[i, j]
    weight = joint[j] ** 2

    def total(value):
        return np.bincount(i, weights=value, minlength=n)

    def peak(value):
        out = np.zeros(n, dtype=np.float32)
        np.maximum.at(out, i, value)
        return out

    mass = total(weight)
    norm = np.maximum(mass, 1e-12)

    def mean(value):
        return total(value * weight) / norm

    # Compare each supported edge with the refined box, in box units.
    delta = ref[j, :4] - d[i, :4]
    delta /= np.maximum(wh[i][:, [0, 1, 0, 1]], 0.25)
    edges = [mean(np.abs(edge)) * 8 for edge in delta.T]
    high = peak(joint[j])
    supported = np.maximum(score, 1e-6)
    return np.column_stack(
        (
            score * 3,
            np.log(supported) / 3,
            log_wh / 3,
            (log_wh[:, 0] - log_wh[:, 1]) / 3,
            wh / size,
            np.exp(-np.maximum(margin, 0) / np.maximum(wh, 1)),
            margin < 1,
            stronger_same,
            stronger_other,
            rival_score * 3,
            rival_score / (score + rival_score + 1e-6),
            rivals.max(1, initial=0),
            peak(prob[j]),
            peak(quality[j]),
            peak(ov),
            high * 3,
            mean(prob[j]),
            mean(quality[j]),
            mean(ov),
            np.sqrt(np.maximum(0, mean(ov**2) - mean(ov) ** 2)) * 6,
            np.log1p(total(ov >= 0.5)) / 2,
            np.log1p(total(ov >= 0.7)) / 2,
            np.log1p(total(ov >= 0.85)) / 2,
            np.log1p(mass / np.maximum(high**2, 1e-12)) / 2,
            mean(ov >= 0.7),
            mean(ov >= 0.85),
            mean((delta[:, 2] - delta[:, 0]) ** 2) * 10,
            mean((delta[:, 3] - delta[:, 1]) ** 2) * 10,
            *edges,
        )
    ).astype(np.float32)


class Head(nn.Module):
    """Residual ranking logits, initialized to reproduce input confidence."""

    def __init__(self, width):
        super().__init__()
        self.classes = nn.Embedding(80, 8)
        self.delta = nn.Sequential(
            nn.Linear(width + 8, 64),
            nn.SiLU(),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        nn.init.normal_(self.classes.weight, std=0.1)
        nn.init.zeros_(self.delta[-1].weight)
        nn.init.zeros_(self.delta[-1].bias)

    def forward(self, x, classes, scores):
        if x.ndim != 2 or classes.shape != x.shape[:1] or scores.shape != classes.shape:
            raise ValueError("Expected features [N,F], class indices [N], scores [N]")
        z = torch.cat((x, self.classes(classes)), dim=1)
        return torch.logit(scores, eps=1e-7) + self.delta(z).squeeze(1)
