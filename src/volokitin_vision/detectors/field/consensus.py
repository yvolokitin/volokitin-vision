"""Optional VV Field consensus scoring after multi-view box voting."""

import numpy as np
import torch
from torchvision.ops import nms

from .decode import prepare, refine


def prepare_views(arrays, recipe, *, person=False):
    """Keep view IDs through person mapping, stable top-k and classwise NMS."""
    tagged = np.empty((sum(map(len, arrays)), 8), dtype=np.float32)
    start = 0
    for view, array in enumerate(arrays):
        stop = start + len(array)
        tagged[start:stop, :7] = array
        tagged[start:stop, 7] = view
        start = stop
    quality = recipe["quality"]
    det, pool = prepare(tagged, quality, recipe["iou"], person=person)
    anchors = refine(det, pool, quality, recipe["vote"], recipe["power"])
    return anchors, pool


def _iou(a, b):
    """One block of at most 64 surviving boxes against one class and view."""
    left = np.maximum(a[:, None, 0], b[None, :, 0])
    top = np.maximum(a[:, None, 1], b[None, :, 1])
    right = np.minimum(a[:, None, 2], b[None, :, 2])
    bottom = np.minimum(a[:, None, 3], b[None, :, 3])
    overlap = np.maximum(right - left, 0) * np.maximum(bottom - top, 0)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return overlap / np.maximum(1e-8, area_a[:, None] + area_b - overlap)


def witnesses(anchors, pool, views, quality):
    """Yield the strongest aligned score per view, plus data for offline ablations.

    Pool column 7 is the view index. Repeated predictions from adjacent
    cells in one view cannot supply evidence for another view.
    """
    for category in np.unique(anchors[:, 4]):
        ids = np.flatnonzero(anchors[:, 4] == category)
        for view in range(views):
            group = pool[(pool[:, 7] == view) & (pool[:, 4] == category)]
            if not len(group):
                continue
            score = group[:, 5] * np.power(group[:, 6], quality)
            for start in range(0, len(ids), 64):
                idx = ids[start : start + 64]
                ov = _iou(anchors[idx], group)
                strength = np.where(ov >= 0.45, ov * score, 0.0).max(axis=1)
                yield idx, view, strength, ov, score, group


def second(strengths):
    """The best support supplied by at least two distinct views."""
    return np.sort(strengths, axis=1)[:, -2]


def _soften(sorted_boxes, threshold, power):
    """Decay likely duplicates using only higher-scoring NMS survivors.

    Compute a single set of survivors per class. Lower ranked boxes can
    never penalize a stronger one. There is no iterative rescoring loop.
    """
    for cls in np.unique(sorted_boxes[:, 4]):
        ids = np.flatnonzero(sorted_boxes[:, 4] == cls)
        subset = sorted_boxes[ids]
        keep = nms(
            torch.from_numpy(subset[:, :4]),
            torch.from_numpy(subset[:, 5]),
            threshold,
        ).numpy()
        rest = np.setdiff1d(np.arange(len(ids)), keep, assume_unique=True)
        for start in range(0, len(rest), 64):
            idx = rest[start : start + 64]
            iou = _iou(subset[idx], subset[keep])
            previous = keep[None, :] < idx[:, None]
            best = np.where(previous, iou, 0).max(axis=1)
            sorted_boxes[ids[idx], 5] *= np.maximum(0.05, 1 - best) ** power
    return sorted_boxes[np.argsort(-sorted_boxes[:, 5], kind="stable")]


def rank(anchors, size, support, *, alpha=0.35, threshold=0.45, power=1):
    """Shrink unconfirmed scores and reduce duplicate scores without deletion."""
    out = anchors.copy()
    if support is not None:
        out[:, 5] -= alpha * np.maximum(out[:, 5] - support, 0)
    out[:, [0, 2]] = np.clip(out[:, [0, 2]], 0, size[0])
    out[:, [1, 3]] = np.clip(out[:, [1, 3]], 0, size[1])
    out = out[(out[:, 0] < out[:, 2]) & (out[:, 1] < out[:, 3])]
    out = out[np.argsort(-out[:, 5], kind="stable")]
    return _soften(out, threshold, power) if threshold else out


def soft_v1(arrays, size, recipe, *, person=False):
    """Opt-in scoring for a checked recipe with two or more distinct views."""
    anchors, pool = prepare_views(arrays, recipe, person=person)
    strengths = np.zeros((len(anchors), len(arrays)), dtype=np.float32)
    for idx, view, strength, *_ in witnesses(
        anchors, pool, len(arrays), recipe["quality"]
    ):
        strengths[idx, view] = strength
    return rank(anchors, size, second(strengths))
