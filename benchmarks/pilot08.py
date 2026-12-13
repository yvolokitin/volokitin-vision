"""Pair source-scale detections across input resolutions and disjoint capture groups."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

from volokitin_vision.datasets.coco import Frame
from volokitin_vision.detectors import Category, Detection
from volokitin_vision.evaluation import average_precision
from volokitin_vision.export import write_json
from volokitin_vision.tiling import grid, nms, whole
from volokitin_vision.tiling.seams import seam_nms

from .collect import _summary, verify
from .pilot05 import counts, cutoff, events
from .protocol import ROOT, locked, top_k

CONFIG = ROOT / "configs/pilot08.json"
PERSON = Category(1, "person", 1)
BASE = "grid-512"
CAP = 500
SMALL = 1024
STATUSES = ("supported", "ambiguous", "reject")


@dataclass
class Sample:
    frame: Frame
    predictions: dict
    times_ms: dict


def _box(row):
    return Detection(**{**row, "window": tuple(row["window"]), "xyxy": tuple(row["xyxy"])})


def _replay(row, params):
    width, height = row["width"], row["height"]
    if params["mode"] not in ("tiled", "whole"):
        raise ValueError("Expected tiled or whole input")
    tiled = params["mode"] == "tiled"
    windows = (grid(width, height, params["tile_size"], params["overlap"]) if tiled
               else whole(width, height))
    stats = row["stats"]
    batch = params["batch_size"]
    sizes = [min(batch, len(windows) - i) for i in range(0, len(windows), batch)]
    if (list(map(tuple, stats["windows"])) != windows or stats["retries"]
            or stats["batch_sizes"] != sizes):
        raise ValueError("Unexpected window plan, batch size or retry")
    candidates = [_box(d) for d in row["candidates"]]
    for d in candidates:
        x, y, r, b = d.xyxy
        if (d.category_id != 1 or d.name != "person" or not 0 < d.score <= 1
                or type(d.tile_id) is not int or not 0 <= d.tile_id < len(windows)
                or d.window != windows[d.tile_id] or not d.window[0] <= x < r <= d.window[2]
                or not d.window[1] <= y < b <= d.window[3]):
            raise ValueError("Invalid source-space candidate")
    merged = (seam_nms if tiled else nms)(candidates, .5)
    predictions = top_k(merged, CAP)
    if (stats["before_frame_cap"] != len(merged)
            or predictions != [_box(d) for d in row["detections"]]):
        raise ValueError("Raw replay differs from saved detections")
    return predictions


def _read(paths, split):
    protocol, digest, _ = locked()
    spec = protocol["diagnostic"]
    config = dict(json.loads(CONFIG.read_bytes()), split=split)
    identity, sources, samples, pixels = None, [], {}, set()
    for path in paths:
        verify(path)
        meta = json.loads((path / "manifest.json").read_bytes())
        if (meta["schema"] != 2 or meta["protocol_sha256"] != digest or meta["config"] != config
                or meta["method_order"] != list(config["methods"])
                or meta["max_detections_per_frame"] != CAP or meta["max_detections_per_input"] != 300
                or meta["backend"] != spec["detector"] or meta["version"] != spec["version"]
                or meta["weights_sha256"] != spec["weights_sha256"]
                or meta["categories"] != [vars(PERSON)]):
            raise ValueError("Expected Pilot 08 RF-DETR Small person records")
        sources.append(meta["manifest_sha256"])
        common = {k: meta[k] for k in ("config_sha256", "protocol_sha256", "weights_sha256", "backend",
                                       "version", "device", "dtype", "runtime", "hardware", "versions")}
        for f in meta["frames"]:
            same = dict(common, width=f["width"], height=f["height"])
            if identity is not None and same != identity:
                raise ValueError("Do not pool different resolutions or detector environments")
            identity = same
            key, sha = f["image_id"], f["pixel_sha256"]
            if key in samples or sha in pixels or not sha or not f["groups"].get("group_id"):
                raise ValueError("Repeated frame ID or pixels, or missing capture group")
            pixels.add(sha)
            ids, boxes = tuple(f["annotation_ids"]), tuple(f["truth_xyxy"])
            if (len(ids) != len(boxes) or len(set(ids)) != len(ids)
                    or any(c != 1 or not (0 <= x < r <= f["width"] and 0 <= y < b <= f["height"])
                           for c, (x, y, r, b) in boxes)):
                raise ValueError("Invalid person ground truth")
            frame = Frame(Path(f["file_name"]), key, f["width"], f["height"], boxes, ids,
                          tuple(f["groups"].items()), sha)
            samples[key] = Sample(frame, {}, {})
        with (path / "frames.jsonl").open(encoding="utf-8") as rows:
            for row in map(json.loads, rows):
                method, sample = row["method"], samples[row["image_id"]]
                sample.predictions[method] = _replay(row, config["methods"][method])
                sample.times_ms[method] = row["stats"]["timings_ms"]["total"]
    return samples, identity, sources


def _labels(path, samples):
    if path is None:
        return {}
    ids = [i for sample in samples.values() for i in sample.frame.annotation_ids]
    if len(set(ids)) != len(ids):
        raise ValueError("Review needs globally distinct annotation IDs")
    labels = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for record in csv.DictReader(stream):
            key, value = int(record["ann_id"]), record["status"]
            if key in labels or value not in STATUSES:
                raise ValueError("Invalid or duplicate review entry")
            labels[key] = value
    if set(labels) != set(ids):
        raise ValueError("Review must cover the exact annotation IDs")
    return labels


def _hits(track, score):
    return {(r["image_id"], i) for r in track for i, confidence in r["hits"] if confidence > score}


def _point(rows, threshold, baseline, labels):
    summary = counts(rows, threshold)
    hits = _hits(rows, threshold)
    small = {(r["image_id"], i) for r in rows for i, area, _ in r["gt"] if area < SMALL}
    # All labels take part in one common assignment, even when disputed.
    summary["small_gained"] = sorted((hits - baseline) & small)
    summary["small_lost"] = sorted((baseline - hits) & small)
    if labels:
        by_status = {}
        for status in STATUSES:
            subset = {pair for pair in small if labels[pair[1]] == status}
            by_status[status] = dict(gt=len(subset), tp=len(subset & hits),
                                     gained=len(subset & (hits - baseline)),
                                     lost=len(subset & (baseline - hits)))
        summary["small_review"] = by_status
    return summary


def summarize(samples, labels=None, calibration=None):
    """Use one cutoff per method, including when breaking down by location."""
    labels = labels or {}
    if not samples:
        raise ValueError("Empty cohort")
    methods = sorted(next(iter(samples.values())).predictions)
    if BASE not in methods or any(set(s.predictions) != set(methods) or k != s.frame.image_id
                                  for k, s in samples.items()):
        raise ValueError("Incomplete paired predictions")
    tracks = {name: [events(s.frame, s.predictions[name]) for s in samples.values()] for name in methods}
    scores = {"fixed": dict.fromkeys(methods, .25),
              "envelope": {m: cutoff(rows, limit=.5, floor=0.) for m, rows in tracks.items()}}
    if calibration:
        scores["from_train"] = calibration
    baseline = {point: _hits(tracks[BASE], t[BASE]) for point, t in scores.items()}
    groups = defaultdict(list)
    for k, s in samples.items():
        groups[dict(s.frame.groups)["group_id"]].append(k)

    def evaluate(keys):
        truth = {k: samples[k].frame.boxes for k in keys}
        results = {}
        for m in methods:
            pred = {k: samples[k].predictions[m] for k in keys}
            timings = _summary([samples[k].times_ms[m] for k in keys])
            rows = [r for r in tracks[m] if r["image_id"] in truth]
            points = {point: _point(rows, t[m], {p for p in baseline[point] if p[0] in truth}, labels)
                      for point, t in scores.items()}
            results[m] = dict(**average_precision(truth, pred, [PERSON], max_detections=CAP),
                              median_ms=timings["p50"], p95_ms=timings["p95"], **points)
        return results

    return {"methods": evaluate(sorted(samples)),
            "scenes": {group: evaluate(sorted(keys)) for group, keys in sorted(groups.items())}}


def _calibrate(train, valid):
    for field in (lambda f: dict(f.groups)["group_id"], lambda f: f.pixel_sha256):
        if {field(s.frame) for s in train.values()} & {field(s.frame) for s in valid.values()}:
            raise ValueError("Train and validation share a capture group or source pixels")
    return {m: cutoff([events(s.frame, s.predictions[m]) for s in train.values()], limit=.5, floor=0.)
            for m in next(iter(train.values())).predictions}


def analyze(paths, *, review=None, train=None):
    samples, identity, sources = _read(paths, "valid")
    calibration, training = None, []
    if train:
        other, env, training = _read([train], "train")
        if any(identity[k] != env[k] for k in identity if k != "config_sha256"):
            raise ValueError("Train and validation environments differ")
        calibration = _calibrate(other, samples)
    report = summarize(samples, _labels(review, samples), calibration)
    return dict(schema=1, purpose="development", reference=BASE, match_iou=.5, fp_per_frame=.5,
                manifests=sources, training_manifests=training, identity=identity,
                review_sha256=hashlib.sha256(review.read_bytes()).hexdigest() if review else None, **report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", nargs="+", required=True, type=Path, help="Paired valid records")
    parser.add_argument("--train", type=Path, help="Separate train records for threshold transfer")
    parser.add_argument("--review", type=Path, help="Optional review CSV with ann_id and status")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_json(args.output, analyze(args.records, review=args.review, train=args.train))


if __name__ == "__main__":
    main()
