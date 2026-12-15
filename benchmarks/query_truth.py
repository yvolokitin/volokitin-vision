"""COCO box supervision for all queries in one image, without a detection cap."""

import numpy as np

_THRESHOLDS = np.linspace(0.50, 0.95, 10)


def _overlap(boxes, extent, truth, crowd):
    """Compute pixel-space COCO IoU. Crowd boxes use intersection over detection."""
    centers = boxes[:, :2] * extent
    half = boxes[:, 2:] * (extent * 0.5)
    lo = np.clip(centers - half, 0, extent)
    hi = np.clip(centers + half, 0, extent)
    widths = hi - lo
    area = widths[:, 0] * widths[:, 1]
    x, y, w, h = truth.T
    dx = np.minimum(hi[:, 0, None], x + w) - np.maximum(lo[:, 0, None], x)
    dy = np.minimum(hi[:, 1, None], y + h) - np.maximum(lo[:, 1, None], y)
    intersection = np.maximum(dx, 0, out=dx) * np.maximum(dy, 0, out=dy)
    union = area[:, None] + w * h - intersection
    union[:, crowd] = area[:, None]
    # A proposal fully outside the image cannot match, including against a crowd.
    np.divide(intersection, union, out=intersection, where=union > 0)
    return intersection


def supervision(boxes, logits, annotations, size, ids):
    """Return float32 class targets [N,C] and top-class box targets [N,5].

    Boxes are normalized cxcywh, size is (width, height) and ids maps each
    logit column to its COCO category ID. A class target is the fraction of
    non-ignored thresholds at which the query is a true positive, or -1 if
    ignored throughout. Regression uses the most frequent valid match of the
    highest-logit class. Ties favor higher IoU, then the later annotation.
    Its weight is that class target, or zero without a positive match.
    """
    boxes = np.asarray(boxes, dtype=np.float64)
    logits = np.asarray(logits)
    extent = np.asarray(size, dtype=np.float64)
    columns = {key: i for i, key in enumerate(ids)}
    if (
        boxes.ndim != 2
        or boxes.shape[1] != 4
        or not columns
        or len(columns) != len(ids)
        or logits.shape != (len(boxes), len(columns))
        or extent.shape != (2,)
        or not np.isfinite(extent).all()
        or (extent <= 0).any()
        or not np.isfinite(boxes).all()
        or (boxes[:, 2:] < 0).any()
        or not np.isfinite(logits).all()
    ):
        raise ValueError("Invalid query boxes, class logits, vocabulary or image size")
    prob = np.zeros(logits.shape, dtype=np.float32)
    reg = np.zeros((len(boxes), 5), dtype=np.float32)
    if not annotations or not len(boxes):
        return prob, reg

    truth = np.asarray([a["bbox"] for a in annotations], dtype=np.float64)
    if (
        truth.shape != (len(annotations), 4)
        or not np.isfinite(truth).all()
        or (truth[:, 2:] < 0).any()
    ):
        raise ValueError("Expected finite COCO xywh annotations")
    crowd = [bool(a.get("iscrowd", False)) for a in annotations]
    try:
        labels = np.asarray([columns[a["category_id"]] for a in annotations])
    except KeyError as exc:
        raise ValueError("Missing or unknown annotation category") from exc

    overlap = _overlap(boxes, extent, truth, crowd)
    q, g = np.nonzero(overlap >= _THRESHOLDS[0])
    if not len(q):
        return prob, reg
    c = labels[g]
    iou = overlap[q, g]
    # COCO uses a stable score sort and accepts the last equally good GT.
    # Only eligible pairs enter the sort. Different classes are independent.
    order = np.lexsort((-g, -iou, q, -logits[q, c], c))
    levels = np.searchsorted(_THRESHOLDS, iou, side="right")
    top = logits.argmax(axis=1).tolist()
    used = [0] * len(truth)
    best = [0] * len(boxes)
    owner = [-1] * len(boxes)
    matches = {}

    # One bit per threshold implements ten independent greedy passes. Crowds
    # never consume a GT or compete with a regular match, even at greater IoU.
    for query, col, gt, level in zip(
        q[order].tolist(), c[order].tolist(), g[order].tolist(), levels[order].tolist()
    ):
        key = (query, col)
        hits, ignored = matches.get(key, (0, 0))
        eligible = (1 << level) - 1
        if crowd[gt]:
            ignored |= eligible
        else:
            acquired = eligible & ~(hits | used[gt])
            used[gt] |= acquired
            hits |= acquired
            if col == top[query] and acquired.bit_count() > best[query]:
                owner[query] = gt
                best[query] = acquired.bit_count()
        matches[key] = hits, ignored

    for key, (hits, ignored) in matches.items():
        count = len(_THRESHOLDS) - (ignored & ~hits).bit_count()
        prob[key] = hits.bit_count() / count if count else -1

    active = np.flatnonzero(best)
    target = truth[np.asarray(owner)[active]]
    target[:, 2:] += target[:, :2]
    reg[active, :4] = np.clip(target / np.tile(extent, 2), 0, 1)
    reg[active, 4] = prob[active, np.asarray(top)[active]]
    return prob, reg
