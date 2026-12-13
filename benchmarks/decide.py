"""Recompute the locked development routing decision without drawing on held-out data."""
from __future__ import annotations

import argparse
from collections import defaultdict
from itertools import groupby
import json
from pathlib import Path
import sys

import numpy as np

from volokitin_vision.datasets import load_dataset
from volokitin_vision.detectors import Detection
from volokitin_vision.tiling import nms
from .collect import verify
from .pilot05 import counts, cutoff, events
from .protocol import locked
from .routing import diagnose
from .selection import merge


def summarize(tracks, protocol):
    """Match at all score prefixes, then take the best legal prefix for each FP cap."""
    spec, product = protocol["diagnostic"], protocol["product_tracks"]
    area = product["small_area_px2"]["max_exclusive"]
    edges = product["person_height_bins_px"][1:-1]
    result = {}
    for name, rows in tracks.items():
        by_group = defaultdict(list)
        for row in rows:
            by_group[row["group"]].append(row)

        def at(threshold):
            return counts(rows, threshold, small_area=area, height_edges=edges)

        fixed = spec["score_exclusive"]
        envelope = {str(cap): at(cutoff(rows, cap, floor=0.)) for cap in product["fp_per_frame"]}
        matched = envelope[str(spec["stop_if"]["matched_fp_per_frame"])]["score_exclusive"]
        scenes = {}
        strata = defaultdict(list)
        for group, subset in by_group.items():
            dense = sum(len(r["gt"]) for r in subset) >= spec["dense_mean_people_per_frame"] * len(subset)
            key = "dense" if dense else "sparse"
            strata[key].extend(subset)
            scenes[group] = dict(stratum=key,
                                  fixed=counts(subset, fixed, small_area=area, height_edges=edges),
                                  matched=counts(subset, matched, small_area=area, height_edges=edges))
        result[name] = dict(fixed=at(fixed), envelope=envelope, scenes=scenes,
                            strata={k: counts(v, matched, small_area=area, height_edges=edges)
                                    for k, v in strata.items()})
    return result


def _gain(rows, metric, product, confidence):
    """Paired scene resampling. Reselect the strongest cheap route in each draw."""
    guided, *cheap = rows
    groups = sorted(guided["scenes"])
    scenes = [[item["scenes"][g][metric] for g in groups] for item in rows]
    gt = np.array([s["small_gt"] for s in scenes[0]])
    tp = np.array([[s["small_tp"] for s in row] for row in scenes])
    if not gt.sum():
        return dict(gain=None, ci=None, valid_draws=0)
    scores = tp.sum(axis=1)
    gain = float((scores[0] - max(scores[1:])) / gt.sum())
    rng = np.random.default_rng(product["bootstrap_seed"])
    draws = []
    remaining = product["bootstrap_replicates"]
    while remaining:
        n = min(remaining, 256)
        remaining -= n
        multiplicity = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=n)
        hits = multiplicity @ tp.T
        difference = hits[:, 0] - hits[:, 1:].max(axis=1)
        total = multiplicity @ gt
        draws.extend(difference[total > 0] / total[total > 0])
    tail = (1 - confidence) / 2
    interval = np.quantile(draws, (tail, 1 - tail)).tolist() if draws else None
    return dict(gain=gain, ci=interval, valid_draws=len(draws))


def decision(results, protocol):
    """Conservative tri-state decision, distinct from the point-estimate stop rule."""
    spec, product = protocol["diagnostic"], protocol["product_tracks"]
    rule = spec["stop_if"]
    budget = spec["decision_budget_pct"]
    rows = [results[f"{name}@{budget}"] for name in ("gt_greedy", *spec["cheap_routes"])]
    guided = rows[0]
    groups = sum(s["fixed"]["small_gt"] > 0 for s in guided["scenes"].values())
    fixed, matched = (_gain(rows, key, product, rule["confidence"]) for key in ("fixed", "matched"))
    a, b = rule["fixed_gain_below"], rule["matched_gain_at_most"]
    result = dict(status="INCONCLUSIVE", fixed=fixed, matched=matched, point_stop=None,
                  groups_with_small=groups, small_gt=guided["fixed"]["small_gt"])
    if fixed["gain"] is not None:
        result["point_stop"] = fixed["gain"] < a or matched["gain"] <= b
    if groups < spec["min_scenes_with_small"] or result["small_gt"] < spec["min_small_people"]:
        result["reason"] = "insufficient small labels or independent groups"
    elif fixed["ci"] is None or matched["ci"] is None:
        result["reason"] = "undefined confidence interval"
    elif fixed["ci"][1] < a or matched["ci"][1] <= b:
        result["status"] = "STOP"
    elif fixed["ci"][0] >= a and matched["ci"][0] > b:
        result["status"] = "CONTINUE"
    else:
        result["reason"] = "interval crosses a decision threshold"
    return result


def _replay(records, data, plans, protocol):
    from volokitin_vision.evaluation import average_precision

    product = protocol["product_tracks"]
    limit = product["max_detections_per_frame"]
    iou = protocol["diagnostic"]["iou"]
    frames = {f.image_id: f for f in data.valid}
    plans = {p["image_id"]: p for p in plans["frames"]}
    tracks, predicted = defaultdict(list), defaultdict(dict)
    # The collector writes all methods for a frame together. Retain the raw
    # low-score grid candidates for just one frame at a time.
    with (records / "frames.jsonl").open(encoding="utf-8") as stream:
        measured = (r for r in map(json.loads, stream) if r["repeat"] == 0)
        for key, group in groupby(measured, key=lambda r: r["image_id"]):
            frame = frames[key]
            rows = {r["method"]: r for r in group}
            for method, row in rows.items():
                det = [Detection(**d) for d in row["detections"]]
                predicted[method][key] = det
                tracks[method].append(events(frame, det, iou=iou))
            coarse = predicted["whole-512"][key]
            proposals = [Detection(**d) for d in rows["grid-1024"]["candidates"]]
            if nms(proposals, iou)[:limit] != predicted["grid-1024"][key]:
                raise ValueError(f"Grid replay mismatch for {key}")
            plan = plans[key]
            for route in plan["routes"]:
                pct = route["budget_pct"]
                if pct == 100:
                    continue
                chosen = route["selected"]
                det = merge(plan["windows"], chosen, coarse, proposals, iou=iou)[:limit]
                name = f"{route['strategy']}@{pct}"
                tracks[name].append(events(frame, det, chosen, iou=iou))
    truth = {key: f.boxes for key, f in frames.items()}
    ap = {name: average_precision(truth, det, data.categories, max_detections=limit)
          for name, det in predicted.items()}
    return tracks, ap


def _limits(meta, summary, ap):
    """Produce prospective validation limits only from eligible CUDA requests."""
    if meta["device"] != "cuda" or not meta["versions"].get("gpu", "").endswith("RTX 3090"):
        return None
    eligible = {}
    for name, stats in summary.items():
        entry, = stats["by_resolution"].values()
        memory = entry["gpu_peak_allocated_bytes"]
        p95 = entry["timings_ms"]["total"]["p95"]
        quality = ap[name]["ap_small"]
        if p95 is not None and memory is not None and quality is not None:
            eligible[name] = dict(ap_small=quality, p95_ms=p95, gpu_peak_allocated_bytes=memory)
    if not eligible:
        return None
    baseline = min(eligible, key=lambda m: (-eligible[m]["ap_small"], eligible[m]["p95_ms"], m))
    return dict(baseline=baseline, **eligible[baseline])


def run(records: Path, dataset: Path):
    protocol, digest, cfg = locked()
    summary = verify(records)
    meta = json.loads((records / "manifest.json").read_text())
    spec = protocol["diagnostic"]
    if (meta.get("schema") != 2 or meta["protocol_sha256"] != digest or meta["config"] != cfg
            or meta["method_order"] != list(cfg["methods"])
            or meta["max_detections_per_frame"] != protocol["product_tracks"]["max_detections_per_frame"]
            or meta["max_detections_per_input"] != spec["max_candidates_per_input"]
            or meta["batch_merge"] != spec["frame_merge"] or meta["weights_sha256"] != spec["weights_sha256"]
            or meta["backend"] != spec["detector"] or meta["version"] != spec["version"]
            or meta["dtype"] != "float32"):
        raise ValueError("Decision requires records matching the locked diagnostic and protocol SHA-256")
    sizes = {(f["width"], f["height"]) for f in meta["frames"]}
    if len(sizes) != 1 or list(next(iter(sizes))) not in protocol["product_tracks"]["sizes"]:
        raise ValueError("Use one native product resolution per decision")
    data = load_dataset(dataset)
    if ([c.name for c in data.categories] != ["person"]
            or any(not dict(f.groups).get("group_id") for f in data.train + data.valid)):
        raise ValueError("A person-only dataset and group_id on both splits are required")
    plans = diagnose(records, data)
    tracks, ap = _replay(records, data, plans, protocol)
    results = summarize(tracks, protocol)
    return dict(protocol_sha256=digest, manifest_sha256=meta["manifest_sha256"],
                config_sha256=meta["config_sha256"], weights_sha256=meta["weights_sha256"],
                size=next(iter(sizes)), methods=results, baseline_ap=ap,
                prospective_limits=_limits(meta, summary, ap), decision=decision(results, protocol))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset", "records", "output"):
        parser.add_argument("--"+key, type=Path, required=True)
    args = parser.parse_args()
    try:
        report = run(args.records, args.dataset)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
        print(json.dumps(report["decision"], indent=2, allow_nan=False))
    except (ValueError, OSError) as exc:
        sys.exit(f"decide: {exc}")
