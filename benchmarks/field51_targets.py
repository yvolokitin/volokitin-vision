"""Training targets for re-ranking a frozen detector's proposals on COCO train2017."""

import numpy as np

_THRESHOLDS = np.linspace(0.50, 0.95, 10)


def targets(d, annotations, category_ids):
    """Fraction of non-ignored thresholds at which a detection is a true positive.

    Rows of d contain xyxy, zero-based head index and parent score, highest
    score first. Keep every supplied row and the original order at score ties.
    Matching uses the COCO all-areas rule for each IoU threshold independently.
    A row ignored at all ten thresholds receives -1 and must be masked in loss.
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
    indices = d[:, 4].astype(np.int64)
    if (
        (d[:, 2:4] <= d[:, :2]).any()
        or (indices != d[:, 4]).any()
        or (indices < 0).any()
        or (indices >= len(categories)).any()
        or (d[1:, 5] > d[:-1, 5]).any()
    ):
        raise ValueError("Invalid detection geometry, class or score order")
    result = np.zeros(len(d), dtype=np.float32)
    if not len(d) or not annotations:
        return result

    gt = np.asarray([a["bbox"] for a in annotations], dtype=np.float64)
    if gt.shape != (len(annotations), 4) or not np.isfinite(gt).all():
        raise ValueError("Expected finite COCO xywh annotations")
    crowd = np.array([bool(a.get("iscrowd", False)) for a in annotations])
    labels = np.array([a["category_id"] for a in annotations])
    same = categories[indices, None] == labels[None, :]
    lo = np.maximum(d[:, None, :2], gt[None, :, :2])
    hi = np.minimum(d[:, None, 2:4], gt[None, :, :2] + gt[None, :, 2:])
    intersection = np.maximum(hi - lo, 0).prod(axis=2) * same
    area = (d[:, 2:4] - d[:, :2]).prod(axis=1, keepdims=True)
    union = area + np.maximum(gt[:, 2:], 0).prod(axis=1) - intersection
    # Crowd overlaps use the detection area as denominator. Only a detection
    # without a regular match can be ignored, even when crowd overlap is higher.
    overlap = intersection / np.where(crowd, area, union)
    ignore = overlap[:, crowd].max(axis=1, initial=0)
    regular = overlap[:, ~crowd]
    taken = np.zeros((len(_THRESHOLDS), regular.shape[1]), dtype=bool)
    for i in np.flatnonzero(overlap.max(axis=1) >= _THRESHOLDS[0]):
        available = np.where(taken, 0.0, regular[i])
        hit = available.max(axis=1, initial=0) >= _THRESHOLDS
        if hit.any():
            # COCO accepts equality during its scan, so the last tied GT wins.
            chosen = regular.shape[1] - 1 - available[hit, ::-1].argmax(axis=1)
            taken[hit, chosen] = True
        valid = np.count_nonzero(hit | (ignore[i] < _THRESHOLDS))
        result[i] = np.count_nonzero(hit) / valid if valid else -1
    return result
