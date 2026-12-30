"""Where does one detector lose AP to another on the same images?

Detections of the same class are paired one to one per image at IoU >= 0.5, best
overlap first. Then parts of the second detector are transplanted into the first:

boxes   paired detections take the partner's coordinates and keep their own score
scores  paired detections take the partner's score and keep their own coordinates
drop    unpaired detections of the first detector are removed
add     unpaired detections of the second detector are added

This uses no labels to build the hybrids. Effects are not additive, so the module
reports each part alone and the cumulative path. Scores of two detectors live on
different scales; `scores` therefore also moves calibration.
"""

import numpy as np


def iou(a, b):
    """IoU of xywh boxes, [n, 4] by [m, 4]."""
    lo = np.maximum(a[:, None, :2], b[None, :, :2])
    hi = np.minimum(a[:, None, :2] + a[:, None, 2:], b[None, :, :2] + b[None, :, 2:])
    inter = np.clip(hi - lo, 0, None).prod(-1)
    return inter / (a[:, 2:].prod(-1)[:, None] + b[:, 2:].prod(-1)[None] - inter).clip(1e-9)


def by_image(rows):
    rows = rows[np.argsort(rows[:, 0], kind="stable")]
    keys, start = np.unique(rows[:, 0], return_index=True)
    return dict(zip(keys.astype(int).tolist(), np.split(rows, start[1:]), strict=True))


def pair(a, b, floor=0.5):
    """Indices of one-to-one same-class pairs, highest IoU first."""
    o = iou(a[:, 1:5], b[:, 1:5]) * (a[:, 6][:, None] == b[:, 6][None])
    i, j = np.nonzero(o >= floor)
    used_a, used_b, out = set(), set(), []
    for k in np.argsort(-o[i, j], kind="stable"):
        p, q = int(i[k]), int(j[k])
        if p not in used_a and q not in used_b:
            used_a.add(p)
            used_b.add(q)
            out.append((p, q))
    return np.array(out, int).reshape(-1, 2)


def hybrid(first, second, boxes=False, scores=False, drop=False, add=False, pairs=None):
    """Rows of the first detector with the chosen parts of the second."""
    a, b = by_image(first), by_image(second)
    empty = np.empty((0, 7))
    out = []
    for key in sorted(set(a) | set(b)):
        x, y = a.get(key, empty).copy(), b.get(key, empty)
        p = pairs[key] if pairs is not None else pair(x, y)
        if boxes:
            x[p[:, 0], 1:5] = y[p[:, 1], 1:5]
        if scores:
            x[p[:, 0], 5] = y[p[:, 1], 5]
        if drop:
            x = x[p[:, 0]]
        if add:
            rest = np.setdiff1d(np.arange(len(y)), p[:, 1])
            x = np.concatenate([x, y[rest]])
        out.append(x)
    return np.concatenate(out)


def all_pairs(first, second):
    a, b = by_image(first), by_image(second)
    empty = np.empty((0, 7))
    return {k: pair(a.get(k, empty), b.get(k, empty)) for k in set(a) | set(b)}
