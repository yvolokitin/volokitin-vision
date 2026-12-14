"""Model and blend selection on prefix-disjoint VisDrone train groups only."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from . import rank32 as rank
from .rank32_cache import digest
from .rank32_train import examples, table

THRESHOLDS = np.linspace(0.50, 0.95, 10)
RECALL = np.linspace(0.0, 1.0, 101)


def blends():
    for gain in (0.0, 0.5, 1.0):
        for base in (0.0, 0.20, 0.40, 0.65):
            for obj in (0.0, 0.5, 1.0):
                yield {"base_weight": base, "object_weight": obj, "gain": gain}


def area(boxes):
    return (boxes[:, 2:4] - boxes[:, :2]).prod(1)


def metrics(frames, *, operating_point=None):
    """Single-class 101-point AP. Each sparse edge carries a mask of eligible IoUs."""
    masks = []
    order = []
    counts = []
    full, small = 0, 0
    for gt, boxes in frames:
        gt, boxes = np.asarray(gt, np.float64), np.asarray(boxes, np.float64)
        if len(boxes) > 500 or np.any(np.diff(boxes[:, 4]) > 0):
            raise ValueError("Expected at most 500 descending scores")
        a, b = area(gt), area(boxes)
        is_small = a < 1024
        full += len(gt)
        small += int(is_small.sum())
        lo = np.maximum(boxes[:, None, :2], gt[None, :, :2])
        hi = np.minimum(boxes[:, None, 2:4], gt[None, :, 2:])
        inter = (hi - lo).clip(min=0).prod(2)
        overlaps = inter / (a[None, :] + b[:, None] - inter)
        flags = np.zeros((len(boxes), 3), dtype=np.int16)
        flags[b >= 1024, 2] = 1023
        used = [[0] * len(gt) for _ in range(2)]
        hits = {}
        ids, targets = np.nonzero(overlaps >= 0.5)
        bound = np.searchsorted(THRESHOLDS, overlaps[ids, targets], side="right")
        for k, j, overlap, count in zip(
            ids.tolist(),
            targets.tolist(),
            overlaps[ids, targets].tolist(),
            bound.tolist(),
            strict=True,
        ):
            hits.setdefault(k, []).append(
                (bool(is_small[j]), overlap, j, (1 << count) - 1)
            )
        for k, possible in hits.items():
            for mode in (0, 1):
                matched = 0
                edges = sorted(
                    possible, reverse=True, key=lambda a: (a[0] or not mode, a[1], a[2])
                )
                for valid, _, j, mask in edges:
                    assigned = mask & ~(matched | used[mode][j])
                    matched |= assigned
                    used[mode][j] |= assigned
                    if valid or mode == 0:
                        flags[k, mode] |= assigned
                    else:
                        flags[k, 2] |= assigned
        flags[:, 2] &= ~flags[:, 1]
        if operating_point is not None:
            retained = boxes[:, 4] > operating_point
            counts.append(
                (len(gt), int(retained.sum()), int((flags[retained, 0] & 1).sum()))
            )
        masks.append(flags)
        order.append(boxes[:, 4])
    if not full or not small:
        raise ValueError("Missing person or small labels")
    scores = np.concatenate(order)
    idx = np.argsort(-scores, kind="stable")
    result = np.concatenate(masks)[idx]
    values = {}
    for mode, name, n_gt in ((0, "ap", full), (1, "ap_small", small)):
        points = []
        for bit in 1 << np.arange(10):
            keep = ((result[:, 2] & bit) == 0) if mode else slice(None)
            correct = (result[keep, mode] & bit) > 0
            c = correct.cumsum()
            precision = c / np.arange(1, len(c) + 1)
            envelope = np.maximum.accumulate(precision[::-1])[::-1]
            samples = np.searchsorted(c / n_gt, RECALL)
            points.append(np.append(envelope, 0.0)[samples].mean())
        values[name] = float(np.mean(points))
        values[name + "50"] = float(points[0])
    # Only the internal selection split may optimize its own threshold.
    tp = ((result[:, 0] & 1) != 0).cumsum()
    ordered = scores[idx]
    if operating_point is not None:
        retained = int((ordered > operating_point).sum())
        correct = int(tp[retained - 1]) if retained else 0
        values.update(
            gt=full,
            small_gt=small,
            tp=correct,
            fp=retained - correct,
            fn=full - correct,
            f1=float(2 * correct / (retained + full)),
            f1_score_exclusive=operating_point,
            gt_dets_tp=counts,
        )
    elif len(ordered):
        cut = np.r_[np.flatnonzero(np.diff(ordered) != 0), len(ordered) - 1]
        k = cut[np.argmax(2 * tp[cut] / (cut + 1 + full))]
        values["f1"] = float(2 * tp[k] / (k + 1 + full))
        values["f1_score_exclusive"] = float(
            ordered[k + 1] if k + 1 < len(ordered) else 0.0
        )
    return values


def rank_key(metrics):
    return ((metrics["ap"] + metrics["ap_small"]) / 2, metrics["ap"], metrics["ap50"])


def predictions(folder, rows, model):
    for _, d in examples(folder, rows):
        proposals = d["proposals"]
        outputs = rank.infer(model, proposals, d["patches"])
        yield d["truth"], proposals, d["size"].tolist(), outputs


def select(folder, checkpoint, output, threads=3):
    torch.set_num_threads(threads)
    start = time.perf_counter()
    model = rank.load(checkpoint)
    rows = sorted(
        (r for r in table(folder) if r["split"] == "select"), key=lambda r: r["name"]
    )
    data = list(predictions(folder, rows, model))
    baseline = metrics((gt, proposals) for gt, proposals, _, _ in data)
    print(
        "base", baseline, "seconds", round(time.perf_counter() - start, 3), flush=True
    )
    tested = []
    for blend in blends():
        scores = metrics((gt, rank.adjust(p, z, hw, **blend)) for gt, p, hw, z in data)
        tested.append({"blend": blend, "metrics": scores})
    chosen = max(tested, key=lambda r: rank_key(r["metrics"]))
    report = {
        "file": checkpoint.name,
        "sha256": digest(checkpoint),
        "mode": model.mode,
        "groups": len({r["name"].split("_")[0] for r in rows}),
        "frames": len(rows),
        "select_inputs": digest(folder / "manifest.json"),
        "baseline": baseline,
        "chosen": chosen,
        "tried": tested,
    }
    print(
        "chosen", chosen, "seconds", round(time.perf_counter() - start, 3), flush=True
    )
    with output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "checkpoint", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--threads", type=int, default=3)
    select(**vars(parser.parse_args()))
