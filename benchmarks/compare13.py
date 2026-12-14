"""Paired decisions for Pilot 13. A persistent miss never earns a success."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np

from . import compare12, full12, full13, geometry10, local13, phase12 as p, sources12

SITES = tuple(sources12.GROUPS)
GROUPS = ("all", *SITES)
TINY = {"all": 127, "uav-lakeside": 44, "uav-residential": 83}
METHODS = local13.METHODS
STAGES = geometry10.STAGES[:4]
# The minimum nonzero pair-rate difference is at least 2/(240*127).
# Different summation orders of the same observations must count as a tie.
RATE_TOLERANCE = 1e-12


def _require(test, message):
    if not test:
        raise ValueError(message)


def table(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def _read(path):
    return json.loads(path.read_bytes())


def success(hits):
    """Probability of matching the same label twice under distinct uniform phases."""
    if not hits or any(k < 0 or k > 16 or k != int(k) for k in hits):
        raise ValueError("Invalid phase counts")
    return dict(hit=sum(hits)/(16*len(hits)), pair_hit=sum(k*(k-1) for k in hits)/(240*len(hits)),
                disagreement=sum(2*k*(16-k) for k in hits)/(240*len(hits)),
                never=hits.count(0), always=hits.count(16), sometimes=len(hits)-hits.count(0)-hits.count(16))


def decision(full, local):
    """Check all paired seeds separately for each location, height and criterion."""
    def index(rows, views):
        keys = {(seed, method, site, view) for seed in p.SEEDS for method in METHODS
                for site in GROUPS for view in views}
        lookup = {(int(r["seed"]), r["method"], r["group"], r.get("view")): r for r in rows}
        _require(keys == set(lookup) and len(rows) == len(keys), "Incomplete or repeated measurements")
        return lookup

    images = index(full, (None,))
    crops = index(local, p.VIEWS)
    checks = []

    def compare(site, metric, view=None):
        data = images if view is None else crops
        paired = []
        for seed in p.SEEDS:
            a, b = [data[seed, method, site, view] for method in METHODS]
            delta = float(b[metric])-float(a[metric])
            _require(math.isfinite(delta), "Nonfinite metric")
            test = dict(seed=seed, change=delta, passed=delta >= 0)
            if metric == "pair_hit":
                change = float(b["hit"])-float(a["hit"])
                _require(math.isfinite(change), "Nonfinite hit rate")
                test.update(hit_change=change, passed=delta > RATE_TOLERANCE and change >= -RATE_TOLERANCE)
            paired.append(test)
        count = sum(r["passed"] for r in paired)
        checks.append(dict(group=site, view=view, metric=metric, pairs=paired, passes=count, passed=count >= 2))

    for site in SITES:
        compare(site, "pair_hit")
    for site in GROUPS:
        compare(site, "ap_small")
    compare("all", "small_tp_at_limit")
    for site in SITES:
        for view in ("8", "16"):
            compare(site, "pair_hit", view)
    return dict(seeds=p.SEEDS, comparisons=checks, advance=all(r["passed"] for r in checks))


def validate_training(models):
    from . import scale11

    specs = {}
    for seed in p.SEEDS:
        for method in METHODS:
            name = f"{method}-{seed}"
            folder = models/name
            r = _read(folder/"report.json")
            counts = r["phase_counts"]
            _require(r["format"] == "vv-shift13/1" and r["parameters"] == 46277
                     and r["checkpoint_sha256"] == p.sha(folder/"model.pt") and r["train_sha256"] == scale11.TRAIN
                     and len(counts) == 16 and counts[0] == 0 and min(counts[1:]) > 0 and sum(counts) == 9000
                     and r["paired_count"] > 0, f"Unexpected sampler or checkpoint for {name}")
            specs[method, seed] = r
        a, b = [specs[method, seed] for method in METHODS]
        local13.validate_pair(seed, a, b)
        _require(a["paired_count"] == b["paired_count"] and a["phase_counts"] == b["phase_counts"],
                 "Different correspondences")
    for field in ("initial_sha256", "batches_sha256"):
        _require(len({r[field] for r in specs.values()}) == 3, "Duplicate seed stream")
    return specs


def local_rows(folder, specs):
    manifest = _read(folder/"manifest.json")
    runs = {(r["method"], r["seed"]): r for r in manifest["runs"]}
    _require(manifest["format"] == "vv-local13/1" and manifest["pixels_sha256"] == compare12.PIXELS
             and manifest["sources_sha256"] == p.sha(folder/"sources.csv") == p.SOURCES
             and manifest["metrics_sha256"] == p.sha(folder/"metrics.csv") and manifest["device"] == "cpu"
             and tuple(manifest["views"]) == p.VIEWS and tuple(map(tuple, manifest["positions"])) == p.POSITIONS
             and tuple(manifest["shifts"]) == p.SHIFTS and set(runs) == set(specs)
             and len(runs) == len(manifest["runs"]), "Unexpected local sources or inputs")
    records = table(folder/"sources.csv")
    computed = []
    for (method, seed), run in runs.items():
        name = f"{method}-{seed}"
        spec = specs[method, seed]
        _require(all(run[k] == spec[k] for k in ("checkpoint_sha256", "final_sha256"))
                 and manifest["torch"] == spec["torch"], "Different local model")
        for stem, suffix in (("raw", "npy"), ("trials", "csv"), ("tracks", "csv")):
            _require(p.sha(folder/f"{stem}-{name}.{suffix}") == run[f"{stem}_sha256"], "Local outputs changed")
        raw = np.load(folder/f"raw-{name}.npy", allow_pickle=False)
        _require(len(raw) == len(records) and local13.stride_error(raw) == run["stride_error"],
                 "Stride check differs")
        measured = compare12.measure(raw, records)
        paired = local13.paired_metrics(raw, records, measured["hit"])
        computed.extend(local13.summarize(method, seed, records, measured, paired))
    _require([{k: str(v) for k, v in row.items()} for row in computed] == table(folder/"metrics.csv"),
             "Local summary differs from raw outputs")
    return computed


def validate_full(folder, spec, frames):
    """Bind the full-frame tables to the same checkpoint and 16 distinct inputs."""
    report = _read(folder/"report.json")
    keys = ("seed", "method", "weight", "anchor", "steps", "checkpoint_sha256", "initial_sha256",
            "batches_sha256", "final_sha256", "train_sha256", "torch")
    _require(all(report[k] == spec[k] for k in keys) and report["device"] == "cpu"
             and report["evaluation_sha256"] == geometry10.FRAMES and tuple(map(tuple, report["phases"])) == p.PHASES,
             "Unexpected full-frame model or data")
    files = {"metrics.csv", "stability.csv", "coverage.csv"}
    files.update(f"phases/{x}-{y}/{name}" for x, y in p.PHASES
                 for name in ("predictions.jsonl", "report.json", "by-gt.csv"))
    _require(report["files"] == {key: p.sha(folder/key) for key in files}, "Full-frame files changed")
    observations, rows, digests = [], [], set()
    for dx, dy in p.PHASES:
        path = folder/"phases"/f"{dx}-{dy}"
        phase = _read(path/"report.json")
        _require(phase["predictions_sha256"] not in digests and (phase["dx"], phase["dy"]) == (dx, dy)
                 and phase["checkpoint_sha256"] == spec["checkpoint_sha256"]
                 and phase["predictions_sha256"] == p.sha(path/"predictions.jsonl")
                 and phase["by_gt_sha256"] == p.sha(path/"by-gt.csv"), "Invalid phase")
        digests.add(phase["predictions_sha256"])
        phase_rows = list(full12.metric_rows(phase))
        samples = []
        for row in table(path/"by-gt.csv"):
            _require((int(row["dx"]), int(row["dy"])) == (dx, dy)
                     and row["hit500"] in ("0", "1") and row["fixed"] in ("0", "1")
                     and int(row["fixed"]) <= int(row["hit500"]), "Invalid match")
            samples.append(dict(group=row["group"], height=float(row["height"]), dx=dx, dy=dy,
                                frame=int(row["frame"]), annotation=int(row["annotation"]),
                                hit500=int(row["hit500"]), fixed=int(row["fixed"])))
        full13.check_phase(frames, dx, dy, phase, samples, spec["checkpoint_sha256"])
        for r in phase_rows:
            short = [s for s in samples if s["height"] < 12 and r["group"] in ("all", s["group"])
                     and (r["cohort"] == "full" or s["frame"] not in full12.BOUNDARY)]
            _require(len(short) == r["tiny_gt"] and all(sum(s[k] for s in short) == r[f"tiny_{k}"]
                                                        for k in ("fixed", "hit500")), "Phase counts differ")
        observations.extend(samples)
        rows.extend(phase_rows)
    stability = full12.stability(observations)
    _require(len(stability) == 407 and len(rows) == 96, "Incomplete validation")
    for result, name in ((stability, "stability"), (rows, "metrics")):
        _require([{k: str(v) for k, v in row.items()} for row in result] == table(folder/f"{name}.csv"),
                 f"Full-frame {name} differs from phase data")
    return stability, [r for r in rows if r["cohort"] == "full"]


def full_rows(spec, stability, metrics):
    for group in GROUPS:
        labels = [r for r in stability if r["height"] < 12 and group in ("all", r["group"])]
        phases = [r for r in metrics if r["group"] == group]
        _require(len(labels) == TINY[group] and [(r["dx"], r["dy"]) for r in phases] == list(p.PHASES)
                 and all(r["tiny_gt"] == len(labels) for r in phases), "Wrong group or phases")
        for field in ("hit500", "fixed"):
            _require(sum(r[field] for r in labels) == sum(r[f"tiny_{field}"] for r in phases),
                     "Mismatched full-frame counts")
        _require(all(0 <= r["unmatched_at_limit"] <= 16 for r in phases), "Exceeded pooled error budget")
        keys = ("ap_small", "ap50_small", "hit500", "tp", "fp", "tiny_hit500", "tiny_fixed", "small_tp_at_limit")
        yield dict(method=spec["method"], seed=spec["seed"], group=group, tiny_gt=len(labels),
                   **success([r["hit500"] for r in labels]),
                   **{key: mean(r[key] for r in phases) for key in keys},
                   **{f"zero_{key}": phases[0][key] for key in keys})


def coverage_rows(spec, rows):
    """Report nominal labels and the mean of the same 32 spatial controls as Pilot 12."""
    population = {}
    for r in rows:
        key = (r["frame"], r["annotation"], int(r["shift"]))
        flags = tuple(int(r[k]) for k in STAGES)
        _require(key not in population and key[2] in geometry10.SHIFTS and flags == tuple(sorted(flags, reverse=True))
                 and set(flags) <= {0, 1} and r["dx"] == r["dy"] == "0", "Invalid coverage")
        population[key] = r["group"]
    for group in GROUPS:
        selection = [r for r in rows if group in ("all", r["group"])]
        labels = {(r["frame"], r["annotation"]) for r in selection}
        _require(len(labels) == TINY[group] and len(selection) == 33*len(labels), "Wrong coverage population")
        for stage in STAGES:
            real = sum(int(r[stage]) for r in selection if int(r["shift"]) == 0)
            shifted = sum(int(r[stage]) for r in selection if int(r["shift"]) != 0)/32
            yield dict(method=spec["method"], seed=spec["seed"], group=group, stage=stage,
                       tiny_gt=len(labels), real=real, shifted=shifted, difference=real-shifted)


def compare(dataset, models, full, local, output):
    from volokitin_vision.datasets import load_dataset
    from . import detail09

    frames = load_dataset(dataset, require_groups=True).valid
    _require(detail09._identity(frames) == geometry10.FRAMES, "Unexpected validation split")
    specs = validate_training(models)
    crops = local_rows(local, specs)
    for row in crops:
        row["disagreement"] = 2*(row["hit"]-row["pair_hit"])
    images, controls = [], []
    for (method, seed), spec in specs.items():
        folder = full/f"{method}-{seed}"
        images.extend(full_rows(spec, *validate_full(folder, spec, frames)))
        controls.extend(coverage_rows(spec, table(folder/"coverage.csv")))
    verdict = decision(images, crops)
    for name, rows in (("full", images), ("local", crops), ("coverage", controls)):
        p.write_table(output/f"{name}.csv", rows)
    (output/"decision.json").write_text(json.dumps(verdict, indent=2, allow_nan=False)+"\n")
    print("Paired trials verified. Advance:", verdict["advance"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset", "models", "full", "local", "output"):
        parser.add_argument("--"+key, type=Path, required=True)
    args = parser.parse_args()
    p.new_folder(args.output, compare, args.dataset, args.models, args.full, args.local)


if __name__ == "__main__":
    main()
