"""Recompute the locked development routing decision without drawing on held-out data."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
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
from .protocol import ROOT, locked
from .routing import diagnose
from .selection import merge


DECISION_PROTOCOL = ROOT / "configs/research-decision-v3.json"
COMPARISON_VERSION = "best-route-or-whole-v1"


def locked_decision():
    """Bind the decision to its implementation and the original collection receipt."""
    protocol, collection_sha, cfg = locked()
    raw = DECISION_PROTOCOL.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != DECISION_PROTOCOL.with_suffix(".sha256").read_text().split()[0]:
        raise ValueError("Decision protocol SHA-256 mismatch")
    rule = json.loads(raw)
    if rule.get("version") != 3 or rule.get("collection_protocol_sha256") != collection_sha:
        raise ValueError("Decision protocol requires its pinned collection protocol")
    if rule.get("decide_sha256") != hashlib.sha256(Path(__file__).read_bytes()).hexdigest():
        raise ValueError("Decision implementation SHA-256 mismatch")
    spec = protocol["diagnostic"]
    budget = spec["decision_budget_pct"]
    expected = dict(version=COMPARISON_VERSION, guided=f"gt_greedy@{budget}",
                    cheap=[f"{name}@{budget}" for name in spec["cheap_routes"]],
                    whole=[name for name, options in cfg["methods"].items() if options["mode"] == "whole"])
    if rule.get("comparison") != expected:
        raise ValueError("Decision comparison version or comparator list mismatch")
    n = rule.get("bootstrap_replicates")
    if type(n) is not int or n <= 0:
        raise ValueError("Invalid decision bootstrap count")
    protocol["product_tracks"]["bootstrap_replicates"] = n
    protocol["decision"] = rule
    return protocol, digest, cfg


def summarize(tracks, protocol):
    """Match at all score prefixes, then take the best legal prefix for each FP cap."""
    spec, product = protocol["diagnostic"], protocol["product_tracks"]
    area = product["small_area_px2"]["max_exclusive"]
    edges = product["person_height_bins_px"][1:-1]
    result = {}
    cohort = None
    for name, rows in tracks.items():
        ids = {row["image_id"]: (row["group"], sorted(row["gt"])) for row in rows}
        if cohort is None:
            cohort = ids
        if not ids or len(ids) != len(rows) or ids != cohort:
            raise ValueError(f"Unpaired decision cohort for {name}: check image IDs, groups and ground truth")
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


def _gain(results, guided, cheap, whole, metric, product, confidence):
    """Compare the guide with the best baseline, paired by capture group."""
    groups = sorted(results[guided]["scenes"])
    names = [guided, *whole, *cheap]
    scenes = [[results[name]["scenes"][g][metric] for g in groups] for name in names]
    gt = np.array([s["small_gt"] for s in scenes[0]])
    tp = np.array([[s["small_tp"] for s in row] for row in scenes])
    if not gt.sum():
        return dict(gain=None, ci=None, valid_draws=0, best_baseline=None,
                    guided_minus_cheap=dict(gain=None, ci=None),
                    best_whole=None, best_cheap=None, cheap_minus_whole=dict(gain=None, ci=None))

    # Scores are pooled true-positive counts with an identical small-GT denominator.
    # Ties in each family follow the order in the pinned configuration.
    first_cheap = 1 + len(whole)
    scores = tp.sum(axis=1)
    w = 1 + int(scores[1:first_cheap].argmax())
    c = first_cheap + int(scores[first_cheap:].argmax())
    best = w if scores[w] >= scores[c] else c
    gain = float((scores[0] - scores[best]) / gt.sum())
    cheap_gain = float((scores[c] - scores[w]) / gt.sum())
    rng = np.random.default_rng(product["bootstrap_seed"])
    draws, cheap_draws, equal_budget_draws = [], [], []
    remaining = product["bootstrap_replicates"]
    while remaining:
        n = min(remaining, 256)
        remaining -= n
        multiplicity = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=n)
        hits = multiplicity @ tp.T
        total = multiplicity @ gt
        valid = total > 0
        # Both winning methods, and which family wins, can change in each draw.
        whole_tp = hits[:, 1:first_cheap].max(axis=1)
        cheap_tp = hits[:, first_cheap:].max(axis=1)
        difference = hits[:, 0] - np.maximum(whole_tp, cheap_tp)
        draws.extend(difference[valid] / total[valid])
        cheap_draws.extend((cheap_tp - whole_tp)[valid] / total[valid])
        equal_budget_draws.extend((hits[:, 0] - cheap_tp)[valid] / total[valid])

    def interval(samples):
        tail = (1 - confidence) / 2
        return np.quantile(samples, (tail, 1 - tail)).tolist() if samples else None

    return dict(gain=gain, ci=interval(draws), valid_draws=len(draws),
                best_baseline=names[best], best_whole=names[w], best_cheap=names[c],
                guided_minus_cheap=dict(gain=float((scores[0] - scores[c]) / gt.sum()),
                                        ci=interval(equal_budget_draws)),
                cheap_minus_whole=dict(gain=cheap_gain, ci=interval(cheap_draws)))


def _comparators(results, protocol):
    """Check all declared families, including in low-level synthetic comparisons."""
    checked, _, _ = locked_decision()
    spec = protocol["diagnostic"]
    if spec["config_sha256"] != checked["diagnostic"]["config_sha256"]:
        raise ValueError("Unexpected diagnostic configuration for decision")
    if (protocol.get("decision") != checked["decision"]
            or spec["decision_budget_pct"] != checked["diagnostic"]["decision_budget_pct"]
            or spec["cheap_routes"] != checked["diagnostic"]["cheap_routes"]):
        raise ValueError("Decision comparison does not match the locked protocol")
    comparison = checked["decision"]["comparison"]
    guided, cheap, whole = comparison["guided"], comparison["cheap"], comparison["whole"]
    cohort = None
    for name in (guided, *whole, *cheap):
        if name not in results:
            raise ValueError(f"Missing decision method: {name}")
        for metric in ("fixed", "matched"):
            scenes = results[name]["scenes"]
            signature = {g: (s[metric]["frames"], s[metric]["gt"], s[metric]["small_gt"])
                         for g, s in scenes.items()}
            if cohort is None:
                cohort = signature
            if not signature or signature != cohort:
                raise ValueError(f"Unpaired decision cohort for {name} at {metric}")
    return guided, cheap, whole


def decision(results, protocol):
    """Conservative tri-state decision, distinct from the point-estimate stop rule."""
    spec, product = protocol["diagnostic"], protocol["product_tracks"]
    rule = spec["stop_if"]
    guided, cheap, whole = _comparators(results, protocol)
    groups = sum(s["fixed"]["small_gt"] > 0 for s in results[guided]["scenes"].values())
    fixed, matched = (_gain(results, guided, cheap, whole, key, product, rule["confidence"])
                      for key in ("fixed", "matched"))
    a, b = rule["fixed_gain_below"], rule["matched_gain_at_most"]
    result = dict(status="INCONCLUSIVE", fixed=fixed, matched=matched, point_stop=None,
                  groups_with_small=groups, small_gt=results[guided]["fixed"]["small_gt"],
                  comparison=protocol["decision"]["comparison"])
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
    protocol, digest, cfg = locked_decision()
    rule = protocol["decision"]
    summary = verify(records)
    meta = json.loads((records / "manifest.json").read_text())
    spec = protocol["diagnostic"]
    if (meta.get("schema") != 2 or meta["protocol_sha256"] != rule["collection_protocol_sha256"]
            or meta["config"] != cfg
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
    return dict(protocol_sha256=digest, protocol_version=rule["version"],
                collection_protocol_sha256=rule["collection_protocol_sha256"],
                decide_sha256=rule["decide_sha256"], manifest_sha256=meta["manifest_sha256"],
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
