"""Audit one-to-one recall on COCO validation boxes longer than 576 px.

Read one or more output directories from benchmarks.field32_coco. Emit one
JSON object per run. This diagnostic uses detections in their original order.
"""

import argparse
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

COCO_SHA256 = "e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def labels(path):
    raw = path.read_bytes()
    require(
        hashlib.sha256(raw).hexdigest() == COCO_SHA256,
        "Expected original COCO val2017 labels",
    )
    data = json.loads(raw)
    ids = sorted(im["id"] for im in data["images"])
    classes = {a["id"] for a in data["categories"]}
    truth = defaultdict(list)
    for a in data["annotations"]:
        if not a["iscrowd"]:
            truth[a["image_id"]].append(a)
    gt = {}
    n = 0
    for ix, annotations in truth.items():
        boxes = np.array([a["bbox"] for a in annotations])
        cls = np.array([a["category_id"] for a in annotations])
        long = np.maximum(boxes[:, 2], boxes[:, 3])
        mask = long > 576
        if mask.any():
            gt[ix] = (boxes, cls, long, mask)
            n += int(mask.sum())
    require(len(ids) == 5000 and n == 607, "Unexpected cohort")
    return ids, classes, gt


def matching(overlap, threshold):
    """Match *all* non-crowd targets first. Last GT wins exact ties as in COCOeval."""
    chosen = np.full(len(overlap), -1)
    for j in np.flatnonzero(np.max(overlap, axis=0) >= threshold):
        v = np.where(chosen < 0, overlap[:, j], -1.0)
        k = len(v) - 1 - np.argmax(v[::-1])
        if v[k] >= threshold:
            chosen[k] = j
    return chosen


def evaluate(source, report, stream, cohort):
    ids, classes, group = cohort
    expected = {
        "labels_sha256": COCO_SHA256,
        "category": "COCO-80",
        "frames": 5000,
        "maxDets": 100,
    }
    require(
        all(report.get(k) == v for k, v in expected.items()),
        f"Bad protocol in {source}",
    )
    digest = hashlib.sha256()
    tp50 = tp75 = count = pred_long = 0
    ratios = []
    greedy_ratios = []
    for ix, line in zip(ids, stream, strict=True):
        digest.update(line)
        obj = json.loads(line)
        rows = obj["rows"]
        require(obj["id"] == ix and len(rows) <= 100, f"Bad image ID or cap for {ix}")
        last = 1.0
        for r in rows:
            require(
                r["image_id"] == ix
                and r["category_id"] in classes
                and 0 <= r["score"] <= last,
                f"Bad rows for {ix}",
            )
            x, y, w, h = r["bbox"]
            require(math.isfinite(x + y + w + h) and min(w, h) > 0, f"Bad box for {ix}")
            pred_long += int(max(w, h) > 576)
            last = r["score"]
        count += len(rows)
        if ix not in group or not rows:
            continue
        truth, cls, long, mask = group[ix]
        box = np.array([r["bbox"] for r in rows])
        side = np.max(box[:, 2:], axis=1)
        category = np.array([r["category_id"] for r in rows])
        tl = np.maximum(truth[:, None, :2], box[None, :, :2])
        br = np.minimum(
            truth[:, None, :2] + truth[:, None, 2:], box[None, :, :2] + box[None, :, 2:]
        )
        intersection = np.maximum(0, br - tl).prod(-1)
        union = (
            truth[:, 2:].prod(-1)[:, None] + box[:, 2:].prod(-1)[None, :] - intersection
        )
        overlap = intersection / union * (cls[:, None] == category[None, :])
        chosen = matching(overlap, 0.50)
        matched = mask & (chosen >= 0)
        tp50 += int(matched.sum())
        tp75 += int((mask & (matching(overlap, 0.75) >= 0)).sum())
        greedy_ratios.extend((side[chosen[matched]] / long[matched]).tolist())
        # Preserve the original geometry audit: largest IoU per GT independent of score.
        supported = mask & (overlap.max(1) >= 0.5)
        best = np.argmax(overlap[supported], axis=1)
        ratios.extend((side[best] / long[supported]).tolist())
    require(
        digest.hexdigest() == report["predictions_sha256"],
        f"Prediction digest mismatch in {source}",
    )
    return {
        "source": source,
        "checkpoint": report["checkpoint_sha256"],
        "predictions_sha256": digest.hexdigest(),
        "views": report["recipe"]["views"],
        "predictions": count,
        "predicted_long": pred_long,
        "gt": 607,
        "images_with_long_gt": len(group),
        "tp50": tp50,
        "tp75": tp75,
        "recall50": 100 * tp50 / 607,
        "recall75": 100 * tp75 / 607,
        "best_iou_n": len(ratios),
        "median_ratio": statistics.median(ratios) if ratios else None,
        "matched_median_ratio": statistics.median(greedy_ratios)
        if greedy_ratios
        else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("sources", nargs="+", type=Path)
    args = parser.parse_args()
    cohort = labels(args.root / "annotations/instances_val2017.json")
    for path in args.sources:
        report = json.loads((path / "report.json").read_bytes())
        with (path / "predictions.jsonl").open("rb") as stream:
            record = evaluate(str(path), report, stream, cohort)
        print(json.dumps(record, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
