"""Original person matching and counting rules used by the frozen routing protocol."""

import math

from volokitin_vision.evaluation import match
from .routing import IOU

FLOOR = 0.01
SMALL = 1024


def events(frame, detections, selected=None, *, iou=IOU):
    """Match once in descending order. Removing a score suffix preserves prefix matches."""
    boxes = [box for _, box in frame.boxes]
    pairs, extra, _ = match(boxes, detections, iou)
    ids = frame.annotation_ids
    return dict(image_id=frame.image_id, group=dict(frame.groups)["group_id"],
                selected=selected, hits=[(ids[i], d.score) for i, d, _ in pairs],
                fp=[d.score for d in extra],
                gt=[(i, (x2-x1)*(y2-y1), y2-y1)
                    for i, (x1, y1, x2, y2) in zip(ids, boxes, strict=True)])


def cutoff(rows, limit=0.5, *, floor=FLOOR):
    """Lowest exclusive threshold satisfying the FP/frame cap, without breaking ties."""
    if not rows or limit < 0:
        raise ValueError("Expected frames and a nonnegative FP budget")
    fp = sorted((s for row in rows for s in row["fp"]), reverse=True)
    budget = math.floor(len(rows) * limit)
    return fp[budget] if len(fp) > budget else floor


def counts(rows, threshold, *, small_area=SMALL, height_edges=(16, 32, 64, 128)):
    def ratio(a, b):
        return a / b if b else None

    gt = tp = fp = small = small_tp = 0
    height = [[0, 0] for _ in range(len(height_edges) + 1)]
    for row in rows:
        hit = {i for i, s in row["hits"] if s > threshold}
        tp += len(hit)
        fp += sum(s > threshold for s in row["fp"])
        for i, area, h in row["gt"]:
            gt += 1
            if area < small_area:
                small += 1
                small_tp += i in hit
            band = sum(h >= edge for edge in height_edges)
            height[band][0] += i in hit
            height[band][1] += 1
    return dict(score_exclusive=threshold, frames=len(rows), gt=gt, tp=tp, fp=fp, fn=gt-tp,
                small_gt=small, small_tp=small_tp, small_recall=ratio(small_tp, small),
                recall=ratio(tp, gt), precision=ratio(tp, tp+fp), fp_per_frame=fp/len(rows),
                height_tp_gt=height)
