"""COCO ranking and per-edge correction targets for the VV Field decoder."""

import numpy as np

_THRESHOLDS = np.linspace(0.50, 0.95, 10)


def targets(d, annotations, category_ids):
    """Return float32 rows [TP fraction, box weight, left, top, right, bottom].

    Detections are pixel xyxy, head index and descending score. Preserve the
    supplied order at ties. A fully ignored row has TP fraction -1. Only a
    positive row gets a regression target, using the most frequent regular
    match across IoU thresholds and offsets relative to the predicted size.
    """
    d = np.asarray(d, dtype=np.float64)
    if d.ndim != 2 or d.shape[1] != 6 or not np.isfinite(d).all():
        raise ValueError("Expected finite [N, 6] detections")
    categories = np.asarray(category_ids)
    if (
        categories.ndim != 1
        or categories.dtype.kind not in "iu"
        or len(set(category_ids)) != len(category_ids)
    ):
        raise ValueError("Expected distinct integer category IDs")
    size = d[:, 2:4] - d[:, :2]
    head = d[:, 4]
    if (
        (size <= 0).any()
        or (head < 0).any()
        or (head >= len(categories)).any()
        or (head != np.floor(head)).any()
        or (d[1:, 5] > d[:-1, 5]).any()
    ):
        raise ValueError("Invalid detection geometry, class or score order")
    result = np.zeros((len(d), 6), dtype=np.float32)
    if not len(d) or not annotations:
        return result

    gt = np.asarray([a["bbox"] for a in annotations], dtype=np.float64)
    if (
        gt.shape != (len(annotations), 4)
        or not np.isfinite(gt).all()
        or (gt[:, 2:] < 0).any()
    ):
        raise ValueError("Expected finite COCO xywh annotations")
    labels = np.asarray([a["category_id"] for a in annotations])
    crowd = np.asarray([bool(a.get("iscrowd", False)) for a in annotations])
    xyxy = gt.copy()
    xyxy[:, 2:] += xyxy[:, :2]
    lo = np.maximum(d[:, None, :2], xyxy[:, :2])
    hi = np.minimum(d[:, None, 2:4], xyxy[:, 2:])
    intersection = np.maximum(hi - lo, 0).prod(axis=2)
    area = size.prod(axis=1, keepdims=True)
    union = area + gt[:, 2:].prod(axis=1) - intersection
    overlap = intersection / np.where(crowd, area, union)
    same = categories[head.astype(np.intp), None] == labels
    rows, cols = np.nonzero(same & (overlap >= _THRESHOLDS[0]))
    if not len(rows):
        return result

    # One bit per threshold implements ten independent greedy assignments.
    # Higher IoU first, then later annotation as in COCOeval. This order
    # also resolves a tie between two owners receiving the same vote count.
    iou = overlap[rows, cols]
    order = np.lexsort((-cols, -iou, rows))
    levels = np.searchsorted(_THRESHOLDS, iou[order], side="right")
    taken = [0] * len(gt)
    hits = [0] * len(d)
    ignored = [0] * len(d)
    votes = [0] * len(d)
    owners = [-1] * len(d)
    for row, col, level in zip(
        rows[order].tolist(), cols[order].tolist(), levels.tolist(), strict=True
    ):
        eligible = (1 << level) - 1
        if crowd[col]:
            # Crowds are reusable and never displace a regular match.
            ignored[row] |= eligible
            continue
        assigned = eligible & ~(taken[col] | hits[row])
        taken[col] |= assigned
        hits[row] |= assigned
        count = assigned.bit_count()
        if count > votes[row]:
            votes[row] = count
            owners[row] = col

    for row in np.unique(rows).tolist():
        valid = len(_THRESHOLDS) - (ignored[row] & ~hits[row]).bit_count()
        result[row, 0] = hits[row].bit_count() / valid if valid else -1
    active = np.flatnonzero(votes)
    result[active, 1] = result[active, 0]
    delta = xyxy[np.asarray(owners)[active]] - d[active, :4]
    result[active, 2:] = np.clip(delta / np.tile(size[active], 2), -0.3, 0.3)
    return result
