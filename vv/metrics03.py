"""One-to-one PR sweeps and mutually exclusive, auditable false-negative labels."""
import numpy as np

from .compare import assignments, nms
from .seams import filter_seams
from .windows03 import support_rule

THRESHOLDS = np.arange(401) / 400
REASONS = ("outside", "cut", "detector", "filter", "threshold")


def xyxy(xywh):
    gt = np.array(xywh, dtype=float).reshape(-1, 4)
    gt[:, 2:] += gt[:, :2]
    return gt


def overlap(a, b):
    """IoU between each pair of boxes in a and b."""
    hi = np.minimum(a[:, None, 2:4], b[None, :, 2:4])
    lo = np.maximum(a[:, None, :2], b[None, :, :2])
    intersection = np.maximum(0, hi - lo).prod(axis=2)
    area_a = (a[:, 2:4] - a[:, :2]).prod(axis=1)
    area_b = (b[:, 2:4] - b[:, :2]).prod(axis=1)
    return intersection / np.maximum(1e-9, area_a[:, None] + area_b - intersection)


def peaks(preds, heat, w, h):
    """Match vv.dynamic.supported, including clipping at the edge."""
    rows, cols = heat.shape
    c = ((preds[:, 0] + preds[:, 2]) * cols / (2*w)).astype(int)
    r = ((preds[:, 1] + preds[:, 3]) * rows / (2*h)).astype(int)
    padded = np.pad(heat, 1)
    return np.maximum.reduce([padded[r+i, c+j] for i in range(3) for j in range(3)])


def accept(scores, supported, thresholds, ratio=.6):
    """RF-DETR uses float32 scores and strict comparisons at the API boundary."""
    if supported is None:
        return scores[:, None] > thresholds.astype('f')
    above_floor = scores[:, None] > (ratio * thresholds).astype('f')
    return above_floor & ((scores[:, None] > thresholds) | supported[:, None])


def sweep(preds, gt, support, thresholds=THRESHOLDS, ratio=.6):
    """Keep raw RF score order at every threshold, including non-monotone support order."""
    keep = accept(preds[:, 4], support, thresholds, ratio)
    used = np.zeros((len(gt), len(thresholds)), dtype=bool)
    pair = overlap(preds, gt)
    for i in np.flatnonzero((pair >= .5).any(axis=1)):
        available = keep[i].copy()
        for j in np.argsort(-pair[i], kind="stable"):
            if pair[i, j] < .5:
                break
            match = available & ~used[j]
            available[match] = False
            used[j] |= match
            if not available.any():
                break
    tp = used.sum(axis=0)
    return np.stack((tp, keep.sum(axis=0)-tp, len(gt)-tp), axis=1)


def metrics(counts):
    tp, fp, fn = map(int, counts)
    return dict(tp=tp, fp=fp, fn=fn, precision=tp / max(1, tp+fp), recall=tp / max(1, tp+fn))


def calibrate(validation_counts, target):
    """Only receives pooled validation counts. No interpolation or empty predictions."""
    tp, fp, _ = validation_counts.T
    valid = np.flatnonzero((tp > 0) & (tp >= target * (tp+fp)))
    if not len(valid):
        raise ValueError(f"No non-empty validation point reaches target precision {target}")
    # More TP first, then fewer FP, then the smaller threshold.
    return int(max(valid, key=lambda i: (tp[i], -fp[i], -i)))


def stages(raw, origins, side, w, h):
    # NMS and the seam rule only inspect scores >= the affected score.
    # Filtering their output by a confidence prefix gives the same answer.
    suppressed = nms(raw)
    return suppressed, filter_seams(suppressed, origins, side, w, h)


def classify(gt, origins, side, raw, suppressed, clean, final, matched, floor):
    """First failed stage. Store supporting evidence, even for partial visibility."""
    corners = np.asarray(origins)
    views = np.column_stack((corners, corners+side))
    hi = np.minimum(views[:, None, 2:], gt[None, :, 2:])
    lo = np.maximum(views[:, None, :2], gt[None, :, :2])
    visible = np.maximum(0, hi-lo).prod(axis=2).max(axis=0) / (gt[:, 2:]-gt[:, :2]).prod(axis=1)
    missed = np.setdiff1d(np.arange(len(gt)), matched)
    initial = overlap(raw, gt[missed])
    after = [overlap(p[p[:, 4] > floor], gt[missed]) for p in (suppressed, clean, final)]
    for col, idx in enumerate(missed):
        hits = initial[:, col] >= .5
        score = float(raw[hits, 4].max(initial=0))
        nms_hit, seam_hit, final_hit = (bool((arr[:, col] >= .5).any()) for arr in after)
        if visible[idx] == 0:
            reason, detail = "outside", "no_intersection"
        elif visible[idx] < 1-1e-9:
            reason, detail = "cut", "partial"
        elif not hits.any():
            reason, detail = "detector", "no_raw_iou50"
        elif score <= floor:
            reason, detail = "threshold", "below_floor"
        else:
            reason = "filter"
            detail = ("nms" if not nms_hit else "seam" if not seam_hit
                      else "support" if not final_hit else "one_to_one")
        yield dict(gt_index=int(idx), reason=reason, detail=detail, visible=float(visible[idx]),
                   best_iou=float(initial[:, col].max(initial=0)), best_matching_score=score,
                   above_floor=score > floor, after_nms=nms_hit, after_seam=seam_hit,
                   after_support=final_hit)


def audit(method, source, heats, view, raw, processed, point=None):
    """Return all threshold counts and optionally the predictions and FN ledger at one point."""
    side, origins = view
    suppressed, clean = processed
    gt = xyxy(source["boxes"])
    support = None
    ratio, gate = support_rule(method)
    if gate is not None:
        support = peaks(clean, heats["v2"], source["width"], source["height"]) >= gate
    counts = sweep(clean, gt, support, ratio=ratio)
    if point is None:
        return counts, None, []
    t = THRESHOLDS[point]
    floor = float(np.float32(ratio*t))
    final = clean[accept(clean[:, 4], support, np.array([t]), ratio)[:, 0]]
    matched = assignments(final, source["boxes"])
    records = list(classify(gt, origins, side, raw, suppressed, clean, final, matched, floor))
    misses = {str(r["gt_index"]): r["reason"] for r in records}
    check = (len(gt)-len(misses), len(final)-len(gt)+len(misses), len(misses))
    if not np.array_equal(counts[point], check):
        raise ValueError(f"Inconsistent FN ledger {source['id']} / {method}")
    detections = [row.tolist()+[int(j)] for row, j in zip(final, matched)]
    return counts, dict(tile=side, origins=origins, detections=detections, misses=misses), records
