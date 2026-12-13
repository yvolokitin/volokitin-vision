"""Validate and compare the nine locked Pilot 11 trials, paired by training seed."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median

from . import geometry10

SITES = ("uav-lakeside", "uav-residential")
GROUPS = ("all", *SITES)
COUNTS = dict(zip(GROUPS, (407, 169, 238)))
TINY = dict(zip(GROUPS, (127, 44, 83)))


def _require(ok, msg):
    if not ok:
        raise ValueError(msg)


def _csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate_pairing(reports):
    """The same number of updates alone does not establish a paired comparison."""
    for key in ("seed", "steps", "initial_sha256", "batches_sha256", "train_sha256",
                "evaluation_sha256", "torch"):
        _require(len({report[key] for report in reports}) == 1, f"Unpaired {key}")


def decision(rows, seeds):
    """Require strict improvement per site and non-inferiority at the pooled cutoff."""
    index = {(r["seed"], r["method"], r["group"]): r for r in rows}
    keys = {(seed, method, site) for seed in seeds for method in ("baseline", "aux", "scale")
            for site in GROUPS}
    _require(len(index) == len(rows) and set(index) == keys and len(set(seeds)) == 3, "Incomplete pairing")
    checks = []
    for control in ("baseline", "aux"):
        for criterion, groups in (("tiny_log_error", SITES), ("ap_small", SITES), ("small_tp_at_limit", ["all"])):
            for site in groups:
                changes, passed = [], 0
                for seed in seeds:
                    delta = index[seed, "scale", site][criterion] - index[seed, control, site][criterion]
                    _require(math.isfinite(delta), "Nonfinite metric")
                    changes.append(delta)
                    if criterion == "tiny_log_error":
                        passed += delta < 0
                    elif criterion == "ap_small":
                        passed += delta > 0
                    else:
                        passed += delta >= 0
                checks.append(dict(control=control, criterion=criterion, group=site, changes=changes,
                                   passes=passed, accepted=passed >= 2))
    return dict(seeds=list(seeds), tests=checks, advance=all(row["accepted"] for row in checks))


def summarize_run(folder, report):
    records = _csv(folder/"geometry/geometry.csv")
    _require(len({(r["frame"], r["annotation"]) for r in records}) == len(records) == COUNTS["all"],
             "Missing or duplicated annotation")
    summary = _csv(folder/"geometry/summary.csv")
    for group in GROUPS:
        metrics = report["metrics"] if group == "all" else report["groups"][group]
        sample = [r for r in records if group in ("all", r["group"])]
        tiny = [r for r in sample if float(r["height"]) < 12]
        _require(len(sample) == COUNTS[group] and len(tiny) == TINY[group], "Wrong population")
        errors = [(abs(math.log(float(r["width_ratio"]))) + abs(math.log(float(r["height_ratio"])))) / 2
                  for r in tiny]
        stat, = (r for r in summary if r["group"] == group and r["band"] == "lt12")
        _require(math.isclose(median(errors), float(stat["median_log_size_error"]), abs_tol=1e-12),
                 "Geometry summary differs")
        pooled = metrics["pooled_threshold"]
        _require(pooled["score_exclusive"] == report["metrics"]["matched"]["score_exclusive"],
                 "Local threshold substituted for the pooled threshold")
        yield dict(seed=report["seed"], method=report["method"], group=group, tiny_gt=len(tiny),
                   tiny_log_error=median(errors), tiny_w_ratio=float(stat["median_width_ratio"]),
                   tiny_h_ratio=float(stat["median_height_ratio"]), tiny_center_px=float(stat["median_center_error"]),
                   tiny_dense=int(stat["dense"]), tiny_shifted=float(stat["control_dense"]),
                   tiny_hit500=report["tiny"][group]["hit500"], tiny_fixed=report["tiny"][group]["fixed"],
                   ap_small=metrics["ap_small"], ap50_small=metrics["ap50_small"],
                   tp=metrics["fixed"]["tp"], fp=metrics["fixed"]["fp"], fn=metrics["fixed"]["fn"],
                   hits500=metrics["hit"]["500"], small_tp_at_limit=pooled["small_tp"],
                   unmatched_at_limit=pooled["fp"])


def compare(models, runs, output):
    from . import scale11

    rows = []
    for seed in scale11.SEEDS:
        reports = []
        for method in scale11.METHODS:
            name = f"{method}-{seed}"
            folder, model = runs/name, models/name
            train = json.loads((model/"report.json").read_bytes())
            r = json.loads((folder/"report.json").read_bytes())
            _require(r["locked"] and r["views"] == 1 and r["device"] == "cpu"
                     and (r["method"], r["seed"], r["steps"]) == (method, seed, scale11.STEPS)
                     and r["evaluation_sha256"] == geometry10.FRAMES and r["train_sha256"] == scale11.TRAIN
                     and r["checkpoint_sha256"] == _digest(model/"model.pt")
                     and r["predictions_sha256"] == _digest(folder/"predictions.jsonl"), name)
            _require(all(r[k] == train[k] for k in ("method", "seed", "steps", "initial_sha256", "final_sha256",
                                                   "batches_sha256", "train_sha256", "checkpoint_sha256")),
                     f"{name}: training and evaluation disagree")
            if seed == 42 and method == "baseline":
                _require(r["predictions_sha256"] == geometry10.PREDICTIONS, "Frozen reference changed")
            files = {f"geometry/{key}.csv" for key in ("geometry", "summary", "totals", "by-gt")}
            if method != "baseline":
                files.add("gate.csv")
            _require({key: _digest(folder/key) for key in files} == r["diagnostic_sha256"],
                     f"{name}: diagnostic records changed")
            reports.append(r)
            rows.extend(summarize_run(folder, r))
        validate_pairing(reports)
    result = decision(rows, scale11.SEEDS)
    output.mkdir(parents=True, exist_ok=False)
    geometry10.save(output/"metrics.csv", rows)
    (output/"decision.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print("Paired trials verified. Advance:", result["advance"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("models", "runs", "output"):
        parser.add_argument("--"+key, type=Path, required=True)
    compare(**vars(parser.parse_args()))
