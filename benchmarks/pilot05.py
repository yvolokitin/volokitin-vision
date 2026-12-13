"""Paired, source-resolution comparison of window budgets and scorer objectives."""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np

from volokitin_vision.datasets import load_dataset
from volokitin_vision.detectors import Detection
from volokitin_vision.evaluation import match
from volokitin_vision.tiling import grid, nms

from . import selection
from .routing import BUDGETS, IOU, SCORE, diagnose

FLOOR = 0.01
SMALL = 1024
METHODS = ("whole-512", "whole-960", "grid-1024", "grid-512")


@dataclass
class Example:
    frame: object
    windows: list
    routes: list
    features: np.ndarray
    coarse: list
    fine: list
    baselines: dict
    limit: int | None = None

    @property
    def boxes(self):
        return [box for _, box in self.frame.boxes]


def examples(dataset, records, split, output):
    """Reuse the checked first-repeat routing diagnostic and its RGB fingerprints."""
    info = diagnose(records, dataset)
    if info["split"] != split:
        raise ValueError(f"Expected {split} records")
    with (output / f"{split}-routes.json").open("x") as f:
        json.dump(info, f, allow_nan=False)
    by_id = {r["image_id"]: r for r in info["frames"]}
    manifest = json.loads((records / "manifest.json").read_text())
    if manifest["score_exclusive"] != FLOOR or info["greedy_target"] != "all_tp":
        raise ValueError("Pilot 05 requires the original floor and all-person target")
    limit = manifest.get("max_detections_per_frame")
    groups = {r["image_id"]: r["groups"] for r in manifest["frames"]}
    rows = {}
    with (records / "frames.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            if r["repeat"] == 0:
                rows[r["image_id"], r["method"]] = r
    data = load_dataset(dataset)
    if len(data.categories) != 1 or data.categories[0].name != "person":
        raise ValueError("This diagnostic requires a person-only COCO export")
    items = []
    for frame in getattr(data, split):
        key = frame.image_id
        if not dict(frame.groups).get("group_id"):
            raise ValueError("Declare the capture group_id for each image")
        if dict(frame.groups) != groups[key]:
            raise ValueError(f"Recorded groups changed for {key}")
        diag = by_id[key]
        baselines = {}
        for method in METHODS:
            row = rows[key, method]
            side = 960 if method == "whole-960" else 512
            if method.startswith("whole"):
                expected = [(0, 0, frame.width, frame.height)]
            else:
                size, overlap = (1024, 192) if method == "grid-1024" else (512, 96)
                expected = grid(frame.width, frame.height, size, overlap)
            if row["stats"]["input_size"] != side or row["stats"]["windows"] != list(map(list, expected)):
                raise ValueError(f"Window or input size mismatch for {method} at {key}")
            candidates = [Detection(**d) for d in row["candidates"]]
            for d in candidates:
                l, t, r, b = d.xyxy
                if (d.category_id != data.categories[0].category_id or not FLOOR < d.score <= 1
                        or d.name != "person" or type(d.tile_id) is not int
                        or not 0 <= d.tile_id < len(expected) or tuple(d.window) != expected[d.tile_id]
                        or not d.window[0] <= l < r <= d.window[2]
                        or not d.window[1] <= t < b <= d.window[3]):
                    raise ValueError(f"Invalid candidate at {key}")
            baselines[method] = [Detection(**d) for d in row["detections"]]
            if nms(candidates, IOU)[:limit] != baselines[method]:
                raise ValueError(f"Candidate replay mismatch for {method} at {key}")
        coarse = baselines["whole-512"]
        fine = [Detection(**d) for d in rows[key, "grid-1024"]["candidates"]]
        x = selection.features(diag["windows"], diag["gradient"], coarse)
        items.append(Example(frame, diag["windows"], diag["routes"], x, coarse, fine, baselines, limit))
    identity = {k: info[k] for k in ("backend", "version", "device", "dtype", "weights_sha256", "protocol_sha256")}
    return items, dict(identity, max_detections_per_frame=limit)


def fit(items, output):
    import torch

    torch.set_num_threads(2)
    x = np.concatenate([r.features for r in items])
    y = np.concatenate([selection.labels(r.windows, r.boxes, r.coarse, r.fine, limit=r.limit)
                        for r in items])
    np.savez(output / "training.npz", features=x, targets=y)
    models, logs = {}, {}
    for j, target in enumerate(selection.OBJECTIVES):
        if np.ptp(y[:, j]) == 0:
            logs[target] = {"skipped": "constant target"}
            continue
        for seed in selection.SEEDS:
            name = f"{target}-{seed}"
            model, trace = selection.train(x, y[:, j], seed)
            path = output / f"{name}.pt"
            model.save(path, target, seed)
            loaded = selection.WindowScorer.load(path)
            if any(model.rank(r.features) != loaded.rank(r.features) for r in items):
                raise ValueError("Restored scorer changed the training ranking")
            models[name] = loaded
            logs[name] = {"mse": trace, "rows": len(x)}
    (output / "training.json").write_text(json.dumps(logs, indent=2))
    return models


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


def replay(items, models):
    tracks = defaultdict(list)
    for r in items:
        for method, detections in r.baselines.items():
            tracks[method].append(events(r.frame, detections))
        plans = [(p["strategy"], p["budget_pct"], p["selected"]) for p in r.routes]
        for name, model in models.items():
            order = model.rank(r.features)
            for pct in BUDGETS:
                plans.append((name, pct, order[:math.ceil(len(order) * pct / 100)]))
        for name, pct, chosen in plans:
            if pct == 100:  # exactly the full grid, already recorded
                continue
            det = selection.merge(r.windows, chosen, r.coarse, r.fine)[:r.limit]
            tracks[f"{name}@{pct}"].append(events(r.frame, det, chosen))
    return tracks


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


def gains(base, other):
    def ids(rows):
        return {(r["image_id"], i) for r in rows for i, s in r["hits"] if s > SCORE}
    a, b = ids(base), ids(other)
    return {"gained": sorted(b-a), "lost": sorted(a-b)}


def run(dataset, train_records, valid_records, output, *, learn=False):
    output.mkdir(parents=True, exist_ok=False)
    train, identity = examples(dataset, train_records, "train", output)
    models = fit(train, output) if learn else {}
    training = replay(train, models)
    thresholds = {name: cutoff(rows) for name, rows in training.items()}
    (output / "thresholds.json").write_text(json.dumps(thresholds, indent=2))
    valid, check = examples(dataset, valid_records, "valid", output)
    if check != identity:
        raise ValueError("Train and validation detector metadata differ")
    validation = replay(valid, models)
    results = {}
    for name, rows in validation.items():
        results[name] = {
            "fixed": counts(rows, SCORE),
            "train_cutoff": counts(rows, thresholds[name]),
            "validation_envelope": counts(rows, cutoff(rows)),
            **gains(validation["whole-512"], rows),
        }
    for split, tracks in (("train", training), ("valid", validation)):
        with (output / f"{split}-events.json").open("x") as f:
            json.dump(tracks, f, allow_nan=False)
    report = dict(identity=identity, area_lt=SMALL, match_iou=IOU, cap_fp_per_frame=0.5,
                  height_edges=[0, 16, 32, 64, 128], results=results)
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset", "train-records", "valid-records", "output"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--learn", action="store_true", help="Fit three scorers per target on train")
    args = parser.parse_args()
    report = run(**vars(args))
    for name, row in report["results"].items():
        fixed = row["fixed"]
        print(name, "TP/FP/FN", *(fixed[k] for k in ("tp", "fp", "fn")), "small", fixed["small_tp"])
