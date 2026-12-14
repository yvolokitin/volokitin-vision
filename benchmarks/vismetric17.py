"""Independent implementation of the VisDrone DET toolkit scoring protocol.

See vismetric17.md for the pinned reference and differences from COCO AP.
Input rows are native VisDrone xywh, score/flag, category, truncation, occlusion.
"""
from __future__ import annotations

import numpy as np


CLASSES = ("pedestrian", "people", "bicycle", "car", "van", "truck",
           "tricycle", "awning-tricycle", "bus", "motor")
LIMITS = (1, 10, 100, 500)
THRESHOLDS = np.arange(50, 96, 5) / 100


def _rows(rows, gt):
    if not isinstance(rows, (list, tuple, np.ndarray)):
        rows = list(rows)
    matrix = np.asarray(rows, dtype=np.float64)
    if matrix.shape == (0,):
        return matrix.reshape((0, 8))
    if matrix.ndim != 2 or matrix.shape[1] != 8 or not np.isfinite(matrix).all():
        raise ValueError("Expected finite VisDrone rows with eight columns")
    if not np.isin(matrix[:, 5], np.arange(12)).all():
        raise ValueError("Expected integer VisDrone category ID 0..11")
    if gt and not np.isin(matrix[:, 4], (0, 1)).all():
        raise ValueError("Expected binary annotation flag")
    # A few original training rows have zero height. The reference keeps
    # these in the denominator, even though no valid detection can hit them.
    extents = matrix[:, 2:4]
    if np.any(extents < 0) or (not gt and np.any(extents == 0)):
        raise ValueError("Invalid box extent")
    return matrix


def _strips(regions, width, height):
    """Cover the union of category-0 pixels with disjoint rectangles.

    The toolkit's one-indexed ignored mask includes both endpoints. Convert
    to half-open intervals to avoid constructing a dense image or double
    counting intersections of multiple ignored rectangles.
    """
    if np.any(regions != np.floor(regions)):
        raise ValueError("Category-0 rectangles require integral coordinates")
    rects = []
    for x, y, w, h in np.maximum(1, regions).tolist():
        if x <= width and y <= height:
            rects.append((x, y, min(width, x+w)+1, min(height, y+h)+1))
    edges = sorted({x for box in rects for x in box[::2]})
    for left, right in zip(edges, edges[1:]):
        intervals = sorted((t, b) for l, t, r, b in rects if l <= left < r)
        previous = 0
        for top, bottom in intervals:
            if bottom > previous:
                yield left, max(previous, top), right, bottom
                previous = bottom


def _drop(rows, strips, width, height):
    # MATLAB round: half away from zero, followed by clamping all four
    # numbers to >= 1. Its summed-area query excludes the top and left edge.
    x, y, w, h = np.maximum(1, np.floor(rows[:, :4] + .5)).T
    l, t = np.minimum(x, width)+1, np.minimum(y, height)+1
    r, b = np.minimum(l+w, width+1), np.minimum(t+h, height+1)
    covered = np.zeros(len(rows))
    for x0, y0, x1, y1 in strips:
        dw = np.maximum(0, np.minimum(r, x1) - np.maximum(l, x0))
        dh = np.maximum(0, np.minimum(b, y1) - np.maximum(t, y0))
        covered += dw*dh
    return rows[covered*2 < w*h]


def _filter(gt, dt, size):
    regions = gt[gt[:, 5] == 0, :4]
    if not len(regions):
        return gt, dt
    if size is None or len(size) != 2 or any(int(v) != v or v < 1 for v in size):
        raise ValueError("Supply image_sizes[name] = (width, height) for ignored regions")
    strips = tuple(_strips(regions, *size))
    return _drop(gt[gt[:, 5] != 0], strips, *size), _drop(dt, strips, *size)


def _match(gt, dt):
    """Return one {-1,0,1} outcome per ranked box and IoU threshold."""
    state = np.zeros((len(dt), len(THRESHOLDS)), dtype=np.int8)
    if not len(gt) or not len(dt):
        return state
    left = np.maximum(dt[:, None, :2], gt[None, :, :2])
    right = np.minimum((dt[:, :2]+dt[:, 2:4])[:, None], (gt[:, :2]+gt[:, 2:4])[None])
    inter = np.maximum(0, right-left).prod(axis=2)
    area = (dt[:, 2]*dt[:, 3])[:, None]
    ignored = gt[:, 4] == 0
    if ignored.any():
        # An ignored object can absorb multiple detections by intersection
        # over detection area. A regular match below overrides this result.
        cover = inter[:, ignored].max(axis=1, keepdims=True) / area
        state[cover >= THRESHOLDS] = -1
    iou = inter / (area + gt[:, 2]*gt[:, 3] - inter)
    iou[:, ignored] = 0
    assigned = np.zeros((len(gt), len(THRESHOLDS)), dtype=bool)
    for d in np.flatnonzero(iou.max(axis=1) >= THRESHOLDS[0]):
        g = np.flatnonzero(iou[d] >= THRESHOLDS[0])
        # Ties in overlap go to the last available annotation.
        for j in g[np.argsort(iou[d, g], kind="stable")[::-1]]:
            take = (~assigned[j]) & (state[d] != 1) & (THRESHOLDS <= iou[d, j])
            assigned[j, take] = True
            state[d, take] = 1
    return state


def _integrate(events, count):
    if not events:
        return np.zeros(len(THRESHOLDS))
    scores, states = zip(*events)
    rank = np.argsort(-np.concatenate(scores), kind="stable")
    outcomes = np.concatenate(states)[rank]
    tp = np.cumsum(outcomes == 1, axis=0)
    used = np.cumsum(outcomes >= 0, axis=0)
    precision = tp / np.maximum(1, used)
    envelope = np.maximum.accumulate(precision[::-1], axis=0)[::-1]
    return (envelope * (outcomes == 1)).sum(axis=0) / count * 100


def _class_metrics(frames, category):
    count = images = 0
    recalls = np.zeros((len(LIMITS), len(THRESHOLDS)))
    events = []
    for gt, dt in frames:
        labels = gt[gt[:, 5] == category]
        images += int(bool(len(labels)))
        # The reference denominator includes class-specific ignore flags.
        count += len(labels)
        indices = np.flatnonzero(dt[:, 5] == category)
        if not len(indices):
            continue
        indices = indices[np.argsort(-dt[indices, 4], kind="stable")]
        ranked = dt[indices]
        outcomes = _match(labels, ranked)
        events.append((ranked[:, 4], outcomes))
        for i, limit in enumerate(LIMITS):
            keep = indices < limit
            # The toolkit cuts the input prefix before selecting a class
            # and sorting. Re-match if an unsorted prefix skips higher scores.
            if np.any(keep[1:] & ~keep[:-1]):
                selected = _match(labels, ranked[keep])
            else:
                selected = outcomes[keep]
            recalls[i] += np.sum(selected == 1, axis=0)
    result = dict(name=CLASSES[category-1], gt=count, images=images)
    ap = _integrate(events, max(count, 1))
    result.update(ap=float(ap.mean()), ap50=float(ap[0]), ap75=float(ap[5]))
    for limit, hits in zip(LIMITS, recalls, strict=True):
        result[f"ar{limit}"] = float(hits.mean() * 100 / max(count, 1))
    return result


def score(ground_truth, predictions, *, image_sizes=None):
    """Score paired mappings keyed by image stem, in points out of 100.

    Keep all eight source columns including ignored regions. For those frames
    pass the original (width, height) via image_sizes. Use an empty iterable
    of rows for an explicit empty response. Provide detections in descending
    confidence order as the toolkit applies its cap to the supplied order.
    """
    if not ground_truth or ground_truth.keys() != predictions.keys():
        raise ValueError("Expected matching, nonempty image sets")
    frames = []
    for name in sorted(ground_truth):
        gt = _rows(ground_truth[name], True)
        dt = _rows(predictions[name], False)
        gt, dt = _filter(gt, dt, None if image_sizes is None else image_sizes.get(name))
        frames.append((gt, dt[:LIMITS[-1]]))
    per_class = {str(k): _class_metrics(frames, k) for k in range(1, len(CLASSES)+1)}
    active = [r for r in per_class.values() if r["images"]]
    if not active:
        raise ValueError("No evaluable classes after ignored-region filtering")
    weights = [r["images"] for r in active]
    result = dict(per_class=per_class, macro_ap=float(np.mean([r["ap"] for r in active])))
    # Upstream evalClass contains one entry per (image, present class).
    for metric in ("ap", "ap50", "ap75", *(f"ar{k}" for k in LIMITS)):
        result[metric] = float(np.average([r[metric] for r in active], weights=weights))
    return result
