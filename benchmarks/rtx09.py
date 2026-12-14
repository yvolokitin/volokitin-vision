"""Independently recount a complete Pilot 09 return, without inference or extraction.

Run from the checkout with pycocotools installed. JSON AP values are fractions.
The official COCO matcher for AP and the pilot's greedy counts have different ties.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import redirect_stdout
import hashlib
from io import StringIO
import json
import math
import random
import statistics
import zipfile

from tools.verify09 import verify
from .reference09 import COHORTS, METHODS, SEED


def _check(actual, expected, field):
    if actual != expected:
        raise ValueError(f"{field}: recomputed {actual!r}, reported {expected!r}")


def _iou(a, b):
    x, y, w, h = a
    i, j, k, l = b
    overlap = max(0, min(x + w, i + k) - max(x, i)) * max(0, min(y + h, j + l) - max(y, j))
    return overlap / (w*h + k*l - overlap)


def _boxes(labels):
    if [c["id"] for c in labels["categories"]] != [1]:
        raise ValueError("Expected person, ID 1")
    boxes = {i["id"]: [] for i in labels["images"]}
    for ann in labels["annotations"]:
        if ann["category_id"] != 1 or ann.get("iscrowd") or ann.get("ignore"):
            raise ValueError("Unexpected category or ignored annotation")
        boxes[ann["image_id"]].append(ann["bbox"])
    return boxes


def _match(truth, predictions):
    """Match one frame. Preserve the earlier GT on equal IoU."""
    remaining = list(truth)
    hits, extra = [], []
    if len(predictions) > 500:
        raise ValueError("Exceeded 500 detections per frame")
    for score, xyxy, _ in sorted(predictions, key=lambda row: (-row[0], row[1], row[2])):
        x, y, r, b = xyxy
        box = (x, y, r-x, b-y)
        if not (0 <= score <= 1 and all(map(math.isfinite, box)) and min(box[2:]) > 0):
            raise ValueError("Invalid detection")
        best, index = max(((_iou(box, q), -j) for j, q in enumerate(remaining)), default=(0, 0))
        if best < .5:
            extra.append(score)
        else:
            hits.append((score, remaining.pop(-index)))
    return hits, extra


def _counts(truth, hits, extra, floor):
    accepted = [box for score, box in hits if score > floor]
    return dict(gt=len(truth), tp=len(accepted), fp=sum(s > floor for s in extra),
                fn=len(truth)-len(accepted), small_gt=sum(w*h < 1024 for _, _, w, h in truth),
                small_tp=sum(w*h < 1024 for _, _, w, h in accepted))


def _ap(labels, rows):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    entries = []
    for row in rows:
        for d in row["detections"]:
            x, y, r, b = d["xyxy"]
            entries.append(dict(image_id=row["image_id"], category_id=1,
                                bbox=[x, y, r-x, b-y], score=d["score"]))
    with redirect_stdout(StringIO()):
        gt = COCO()
        gt.dataset = labels
        gt.createIndex()
        if entries:
            predictions = gt.loadRes(entries)
        else:
            predictions = COCO()
            predictions.dataset = dict(labels, annotations=[])
            predictions.createIndex()
        audit = COCOeval(gt, predictions, "bbox")
        audit.params.imgIds = [r["image_id"] for r in rows]
        audit.params.maxDets = [1, 10, 500]
        # COCO uses an inclusive upper limit. Pilot 09 requires area < 1024.
        audit.params.areaRng[1][1] = math.nextafter(1024., -math.inf)
        audit.evaluate()
        audit.accumulate()
    p = audit.eval["precision"]
    result = {}
    for key, data in (("ap", p[:, :, 0, 0, -1]), ("ap50", p[0, :, 0, 0, -1]),
                      ("ap_small", p[:, :, 0, 1, -1]), ("ap50_small", p[0, :, 0, 1, -1])):
        valid = data[data >= 0]
        result[key] = float(valid.mean()) if valid.size else None
    return result


def quality(labels, rows, gate=False):
    boxes = _boxes(labels)
    ids = [row["image_id"] for row in rows]
    expected = {min(i for i, gt in boxes.items() if gt)} if gate else set(boxes)
    if not ids or len(ids) != len(set(ids)) or set(ids) != expected:
        raise ValueError("Unexpected, missing or duplicate image ID")
    truth, hits, extra = [], [], []
    for row in rows:
        gt = boxes[row["image_id"]]
        detections = row["detections"]
        if any(d["category_id"] != 1 for d in detections):
            raise ValueError("Unexpected detection category")
        matched, unmatched = _match(gt, [(d["score"], d["xyxy"], d["tile_id"]) for d in detections])
        truth.extend(gt)
        hits.extend(matched)
        extra.extend(unmatched)
    # Pooled development threshold, with strict ties. Never use as a deployment threshold.
    budget = len(ids) // 2
    threshold = sorted(extra, reverse=True)[budget] if len(extra) > budget else 0.
    result = dict(max_detections=500, **_ap(labels, rows))
    for key, floor in (("fixed", .25), ("matched", threshold)):
        result[key] = dict(frames=len(ids), score_exclusive=floor, **_counts(truth, hits, extra, floor))
    result["short_gt"] = sum(box[3] < 12 for box in truth)
    result["short_top500"] = sum(box[3] < 12 for _, box in hits)
    result["short_fixed"] = sum(box[3] < 12 and score > .25 for score, box in hits)
    return result


def _verify_quality(result, metrics, gate=False):
    if gate and not result["fixed"]["tp"]:
        raise ValueError("No training-frame match at the gate")
    _check(result["max_detections"], metrics["max_detections"], "max_detections")
    for key in ("fixed", "matched"):
        for field, value in result[key].items():
            _check(value, metrics[key][field], f"{key}.{field}")
    for key in ("ap", "ap50", "ap_small", "ap50_small"):
        value, reported = result[key], metrics[key]
        if value is None or reported is None or not math.isclose(value, reported, abs_tol=1e-12, rel_tol=0.):
            _check(value, reported, key)


def timing(boxes, rows, ref):
    """Use all requests for latency, but only the first pass for counts."""
    values = sorted(r["latency_ms"] for r in rows)
    _check(len(values), ref["samples"], "samples")
    latency = dict(p50=statistics.median(values), p95=values[math.ceil(len(values)*.95)-1],
                   mean=statistics.mean(values))
    _check(latency, ref["latency_ms"], "latency_ms")
    _check(1000 / latency["mean"], ref["fps"], "fps")
    peak = max(r["gpu_peak_allocated_bytes"] for r in rows)
    _check(peak, ref["gpu_peak_allocated_bytes"], "peak allocation")
    counts = Counter()
    for row in rows:
        if row["repeat"] != 0:
            continue
        truth = boxes[row["image_id"]]
        pred = row["detections_xyxy_score"]
        _check(len(pred), min(500, row["before_cap"]), "top 500")
        if any(p[4] <= .25 for p in pred):
            raise ValueError("Reference score below cutoff")
        hits, extra = _match(truth, [(score, (x, y, r, b), 0) for x, y, r, b, score in pred])
        current = _counts(truth, hits, extra, .25)
        _check(current, row["counts"], "frame counts")
        counts.update(current)
    _check(dict(counts), ref["fixed"], "reference counts")
    return dict(samples=len(values), latency_ms=latency, gpu_peak_allocated_bytes=peak,
                fixed=dict(counts))


def _batches(domain, method):
    if method == "whole-2048":
        return [1]
    sizes = [4, 4, 4, 3] if domain == "uav" else [4]*11 + [1]
    return sizes + [1] if method == "context-512" else sizes


def _order(report):
    rng = random.Random(SEED)
    methods = list(METHODS)
    for domain, (width, height, count) in COHORTS.items():
        group = report["cohorts"][domain]
        _check((group["width"], group["height"], group["frames"]), (width, height, count), domain)
        ids = [row["image_id"] for row in group["sources"]]
        for _ in range(report["warmup"]):
            rng.sample(methods, len(methods))
        for repeat in range(report["repeats"]):
            for idx in rng.sample(ids, count):
                for method in rng.sample(methods, len(methods)):
                    yield domain, idx, repeat, method


def _reference(kit, archive):
    report = json.loads(archive.read("reference/reference/report.json"))
    _check(report["methods"], METHODS, "reference methods")
    _check((report["iou"], report["score_exclusive"], report["max_per_frame"],
            report["max_per_input"], report["seed"], report["dtype"]),
           (.5, .25, 500, 300, SEED, "float32"), "reference settings")
    groups = defaultdict(list)
    with archive.open("reference/reference/frames.jsonl") as stream:
        for row, expected in zip(map(json.loads, stream), _order(report), strict=True):
            domain, method = row["cohort"], row["method"]
            _check((domain, row["image_id"], row["repeat"], method), expected, "measurement order")
            batches = _batches(domain, method)
            _check((row["windows"], row["batch_sizes"]), (sum(batches), batches), "batches")
            groups[domain, method].append(row)
    result = {}
    for domain, info in report["cohorts"].items():
        raw = kit.read(f"data/{domain}/valid/_annotations.coco.json")
        _check(hashlib.sha256(raw).hexdigest(), info["annotations_sha256"], domain)
        boxes = _boxes(json.loads(raw))
        result[domain] = {m: timing(boxes, groups.pop((domain, m)), ref)
                          for m, ref in info["methods"].items()}
    if groups:
        raise ValueError("Unexpected group in timing log")
    return result


def _verify_rf(stats, report):
    for key in ("weights_sha256", "input_size"):
        _check(stats[key], report[key], key)
    _check((stats["mode"], stats["score"], stats["iou"], stats["retries"]),
           ("tiled", 0., .5, []), "transfer settings")
    _check(stats["batch_sizes"], _batches("uav", "grid-512"), "4K batches")
    windows = [[x, y, x+1024, y+1024] for y in (0, 832, 1136) for x in (0, 832, 1664, 2496, 2816)]
    _check(stats["windows"], windows, "4K windows")


def recount(kit, results):
    # Keep both archives open across verification and the second pass.
    with open(kit, "rb") as source, open(results, "rb") as returned:
        checked = verify(source, returned)
        _check(checked["status"], "PASS", "complete handoff required")
        with zipfile.ZipFile(source) as inputs, zipfile.ZipFile(returned) as archive:
            reference = _reference(inputs, archive)
            jobs = {}
            for name, job in json.loads(archive.read("plan.json")).items():
                if job["kind"] == "reference":
                    continue
                gate = job.get("overfit", False)
                split = "train" if gate else "valid"
                labels = inputs.read(f"data/{job['dataset']}/{split}/_annotations.coco.json")
                report = json.loads(archive.read(f"{name}/eval/report.json"))
                with archive.open(f"{name}/eval/predictions.jsonl") as stream:
                    rows = list(map(json.loads, stream))
                if job["kind"] in ("coco", "rf"):
                    for row in rows:
                        _verify_rf(row["stats"], report)
                jobs[name] = quality(json.loads(labels), rows, gate)
                _verify_quality(jobs[name], report["metrics"], gate)
    return dict(verification=checked, jobs=jobs, reference=reference)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kit", required=True)
    parser.add_argument("--results", required=True)
    print(json.dumps(recount(**vars(parser.parse_args())), indent=2, allow_nan=False))
