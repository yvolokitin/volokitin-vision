"""Independent pre-NMS coverage targets for VV Field P2 proposals."""

import numpy as np

_THRESHOLDS = np.linspace(0.50, 0.95, 10)


def targets(rows, annotations, categories, size, scaled):
    """Return one float32 target per raw [xyxy, class, p, quality, rank] row.

    Clip to the actual resized image and map back to source pixels. Each
    proposal independently takes its best same-class regular IoU. Invalid
    proposals are ignored (-1). A same-class crowd covering at least half the
    proposal also gives -1 unless there is a regular match at IoU >= 0.50.
    """
    rows = np.asarray(rows, dtype=np.float32)
    if rows.ndim != 2 or rows.shape[1] != 8:
        raise ValueError("Expected N x 8 raw proposals")
    cats = np.asarray(categories)
    if (
        cats.ndim != 1
        or cats.dtype.kind not in "iu"
        or not len(cats)
        or len(set(categories)) != len(cats)
    ):
        raise ValueError("Expected unique integer category IDs")
    dims = np.asarray([size, scaled], dtype=np.float64)
    if dims.shape != (2, 2) or not np.isfinite(dims).all() or (dims <= 0).any():
        raise ValueError("Expected positive source and resized dimensions")
    result = np.full(len(rows), -1, np.float32)
    head = rows[:, 4]
    valid = (
        np.isfinite(rows).all(1)
        & (rows[:, 7] > 0)
        & (head >= 0)
        & (head < len(cats))
        & (head == np.floor(head))
    )
    # Match the float32 rounding in field_decoder_data.seed_rows, including
    # independent scale factors when the shorter side was rounded.
    boxes = np.clip(rows[:, :4], 0, np.tile(dims[1], 2))
    boxes = np.clip(boxes * np.tile(dims[0] / dims[1], 2), 0, np.tile(dims[0], 2))
    boxes = boxes.astype(np.float32).astype(np.float64)
    ids = np.flatnonzero(
        valid & (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    )
    result[ids] = 0
    if not len(ids) or not annotations:
        return result

    gt = np.asarray([a["bbox"] for a in annotations], dtype=np.float64)
    if (
        gt.shape != (len(annotations), 4)
        or not np.isfinite(gt).all()
        or (gt[:, 2:] < 0).any()
    ):
        raise ValueError("Expected finite COCO xywh annotations")
    labels = np.asarray([a["category_id"] for a in annotations])
    crowd = np.asarray([bool(a.get("iscrowd", 0)) for a in annotations])
    # Gather only same-class pairs before computing intersections.
    i, j = np.nonzero(cats[head[ids].astype(np.intp), None] == labels)
    if not len(i):
        return result
    i = ids[i]
    x, y, r, b = boxes[i].T
    l, t, w, h = gt[j].T
    intersection = np.maximum(0, np.minimum(r, l + w) - np.maximum(x, l))
    intersection *= np.maximum(0, np.minimum(b, t + h) - np.maximum(y, t))
    area = (r - x) * (b - y)
    ignored = crowd[j]
    result[i[ignored & (intersection >= 0.5 * area)]] = -1
    overlap = intersection / (area + w * h - intersection)
    hit = ~ignored & (overlap >= 0.50)
    if hit.any():
        fractions = np.searchsorted(_THRESHOLDS, overlap[hit], side="right") / 10
        np.maximum.at(result, i[hit], fractions.astype(np.float32))
    return result
