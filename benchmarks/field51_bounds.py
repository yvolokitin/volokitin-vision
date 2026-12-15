"""Upper bounds on COCO box AP for fixed geometry, including cached proposals.

Each class and IoU threshold gets a separate optimal one-to-one matching and
perfect precision until its last reachable recall sample. One score ordering
need not attain these optima. The relaxed bound also permits using the same
box in different classes. Both bounds concern only the saved coordinates.

Requires NumPy and pycocotools. Pass --root and one or more evaluation
directories containing report.json and predictions.jsonl.
"""

import argparse
import io
import json
from contextlib import redirect_stdout
from itertools import groupby
from operator import itemgetter
from pathlib import Path

import numpy as np

from .field32_bootstrap import VAL_SHA, predictions, read_report, require, sha

THRESHOLDS = np.linspace(0.50, 0.95, 10)


def cardinality(edges):
    """Maximum number of matches with eligible edges from labels to boxes."""
    neighbors = [np.flatnonzero(row).tolist() for row in edges]
    owner = {}

    def assign(label, visited):
        # A path visits each candidate at most once.
        for box in neighbors[label]:
            if box in visited:
                continue
            visited.add(box)
            if box not in owner or assign(owner[box], visited):
                owner[box] = label
                return True
        return False

    return sum(assign(i, set()) for i in range(len(neighbors)))


def match_counts(overlap):
    """Count attainable TPs at every threshold for one image and class."""
    counts = np.zeros(len(THRESHOLDS), dtype=np.int64)
    if not overlap.size:
        return counts
    if min(overlap.shape) == 1:
        return (THRESHOLDS <= overlap.max()).astype(np.int64)
    for i, t in enumerate(THRESHOLDS):
        edges = overlap >= t
        if not edges.any():
            break
        counts[i] = cardinality(edges)
    return counts


def summarize(matches, totals):
    """Macro average across classes with labels and the ten COCO thresholds."""
    require(totals.any(), "No non-crowd labels")
    valid = totals > 0
    tp = matches[valid]
    n = totals[valid, None]
    # Exact grid 0, 0.01, ..., 1. No TP means zero precision even at recall 0.
    points = np.where(tp > 0, 1 + (100 * tp) // n, 0)
    return {
        "AP_upper": float(points.mean() * 100 / 101),
        "AP_upper_by_iou": (points.mean(axis=0) * 100 / 101).tolist(),
        "max_tp_by_iou": tp.sum(axis=0).tolist(),
    }


def bounds(gt, rows):
    """Use image-ordered, validated COCO predictions and non-crowd labels."""
    from pycocotools.mask import iou

    index = {k: i for i, k in enumerate(sorted(gt.cats))}
    totals = np.zeros(len(index), dtype=np.int64)
    for a in gt.anns.values():
        if not a["iscrowd"]:
            totals[index[a["category_id"]]] += 1
    fixed = np.zeros((len(index), len(THRESHOLDS)), dtype=np.int64)
    relaxed = np.zeros_like(fixed)
    for image_id, group in groupby(rows, key=itemgetter("image_id")):
        truth = [a for a in gt.imgToAnns[image_id] if not a["iscrowd"]]
        if not truth:
            continue
        detections = list(group)
        overlaps = iou(
            np.asarray([d["bbox"] for d in detections], dtype=float),
            np.asarray([a["bbox"] for a in truth], dtype=float),
            [0] * len(truth),
        ).T
        labels = np.array([a["category_id"] for a in truth])
        predicted = np.array([d["category_id"] for d in detections])
        for category in np.unique(labels):
            eligible = overlaps[labels == category]
            i = index[category]
            fixed[i] += match_counts(eligible[:, predicted == category])
            relaxed[i] += match_counts(eligible)
    return {
        "non_crowd_labels": int(totals.sum()),
        "iou_thresholds": THRESHOLDS.tolist(),
        "fixed_classes": summarize(fixed, totals),
        "relaxed_cross_class_reuse": summarize(relaxed, totals),
    }


def evaluate(gt, folder):
    _, meta = read_report(folder)
    rows = predictions(folder / "predictions.jsonl", gt, meta["predictions_sha256"])
    return {
        "source": str(folder),
        "labels_sha256": VAL_SHA,
        **meta,
        "frames": len(gt.imgs),
        "predictions": len(rows),
        **bounds(gt, rows),
    }


def cached_rows(manifest, cache, stage):
    """Audit the available geometry before and after the parent's NMS."""
    from .field51 import LIMIT, coco_rows, decode, samples

    ids = [category[0] for category in manifest["categories"]]
    if stage == "refined150":
        for key, d, _ in samples(manifest, cache):
            yield from coco_rows(key, d, ids, LIMIT)
        return
    for (key, _, _, count), array in zip(manifest["images"], cache, strict=True):
        raw = array[:count]
        if stage == "proposals":
            d = raw[:, :6]
        elif stage == "nms_only":
            d = decode.suppress(
                raw, quality=1.0, iou=manifest["recipe"]["iou"], top=LIMIT
            )
        elif stage == "suppressed":
            d, _ = decode.prepare(raw, 1.0, manifest["recipe"]["iou"])
        else:
            raise ValueError("Unknown stage")
        # Only coordinates and class enter the bound. Scores are ignored.
        yield from coco_rows(key, d, ids, LIMIT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--cache", type=Path, help="Also audit the single-view proposal cache"
    )
    parser.add_argument("sources", nargs="*", type=Path)
    args = parser.parse_args()
    if not args.sources and args.cache is None:
        parser.error("Provide evaluation directories or --cache")
    labels = args.root / "annotations/instances_val2017.json"
    require(sha(labels) == VAL_SHA, "Expected original COCO val2017 annotations")
    from pycocotools.coco import COCO

    with redirect_stdout(io.StringIO()):
        gt = COCO(str(labels))
    for folder in args.sources:
        print(json.dumps(evaluate(gt, folder), allow_nan=False), flush=True)
    if args.cache:
        from .field51 import read_cache

        manifest, cache, _ = read_cache(args.root, args.cache, "val2017")
        for stage in ("proposals", "nms_only", "suppressed", "refined150"):
            result = bounds(gt, cached_rows(manifest, cache, stage))
            print(
                json.dumps(
                    {
                        "stage": stage,
                        "cache_sha256": manifest["proposals_sha256"],
                        **result,
                    },
                    allow_nan=False,
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
