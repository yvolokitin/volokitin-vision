"""Audit paired runs and apply the spatial and context selection rules."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from . import geometry10 as geo
from .rank10 import sha

SEEDS = (42, 17, 91)
GROUPS = ("all", "uav-lakeside", "uav-residential")


def read(path, seed):
    report = json.loads((path/"report.json").read_text())
    if (report["evaluation_sha256"] != geo.FRAMES or report["seed"] != seed or report["steps"] != 3000
            or set(report["groups"]) != set(GROUPS)
            or set(report["files"]) != {"coverage.csv", "predictions.jsonl"}
            or any(sha(path/k) != v for k, v in report["files"].items())):
        raise ValueError(f"Unverified observations in {path}")
    with (path/"coverage.csv").open() as stream:
        samples = list(csv.DictReader(stream))
    identities = [(r["frame"], r["annotation"], r["shift"]) for r in samples]
    if len(identities) != 407+127*32 or len(set(identities)) != len(identities):
        raise ValueError("Duplicate or missing label control")
    results = {}
    for group in GROUPS:
        item = report["groups"][group]
        selected = [s for s in samples if group == "all" or s["group"] == group]
        short = [s for s in selected if float(s["height"]) < 12]
        subset = [s for s in short if int(s["shift"]) == 0]
        if (len(short) != 33*item["short_gt"] or len(subset) != item["short_gt"]
                or sum(bool(s["score"]) for s in subset) != item["short_hits"]):
            raise ValueError("Short labels do not match inference summary")
        row = dict(seed=seed, group=group, head=report["head"], context=report["context"],
                   parameters=report["parameters"], ap=item["ap"], ap_small=item["ap_small"],
                   ap50_small=item["ap50_small"], mean_ms=report["mean_ms"],
                   short_hits=item["short_hits"], short_fixed=item["short_fixed"],
                   budget_hits=item["matched"]["small_tp"], budget_fp=item["matched"]["fp"])
        row.update({k: item["fixed"][k] for k in ("tp", "fp", "fn", "small_tp")})
        for stage in geo.STAGES[:4]:
            row[stage] = sum(int(s[stage]) for s in subset)
            row[stage+"_shift"] = sum(int(s[stage]) for s in short if int(s["shift"]))/32
        results[group] = row
    if results["all"]["budget_fp"] > 16:
        raise ValueError("Exceeded the unmatched budget")
    return report, results, identities


def decide(baseline, control, candidate):
    def avg(rows, key):
        return mean(r["all"][key] for r in rows)

    votes = {site: [v[site]["ap_small"] > c[site]["ap_small"]
                    for c, v in zip(control, candidate, strict=True)] for site in GROUPS[1:]}
    conditions = {"both_sites_in_two_pairs": sum(map(all, zip(*votes.values(), strict=True))) >= 2}
    for key in ("budget_hits", "short_hits"):
        conditions[key] = avg(candidate, key) >= max(avg(baseline, key), avg(control, key))
    conditions["ap_small"] = avg(candidate, "ap_small") >= avg(baseline, "ap_small")
    return dict(pass_all=all(conditions.values()), checks=conditions, votes=votes, seeds=SEEDS)


def compare(paths, output):
    flat, runs, summaries = [], [], []
    for seed in SEEDS:
        triplet = [read(Path(f"{prefix}-{seed}"), seed) for prefix in paths]
        reports = [r for r, _, _ in triplet]
        signatures = {(r["train_sha256"], r["batches_sha256"]) for r in reports}
        arms = [(r["head"], r["context"]) for r in reports]
        if (len(signatures) != 1 or len({tuple(t[2]) for t in triplet}) != 1
                or any(reports[1][k] != reports[2][k] for k in ("parameters", "initial_sha256"))
                or not (arms == [("original", "off"), ("coarse", "off"), ("dense", "off")]
                        or arms == [(arms[0][0], v) for v in ("off", "local", "pyramid")])
                or (runs and runs[0] != arms)):
            raise ValueError("Mismatched paired experiment")
        runs.append(arms)
        summaries.append([rows for _, rows, _ in triplet])
        flat.extend(row for _, rows, _ in triplet for row in rows.values())
    decision = decide(*zip(*summaries, strict=True))
    output.mkdir(parents=True, exist_ok=False)
    geo.save(output/"scores.csv", flat)
    means = []
    for head, context in runs[0]:
        for group in GROUPS:
            rows = [r for r in flat if (r["head"], r["context"], r["group"]) == (head, context, group)]
            row = dict(head=head, context=context, group=group)
            row.update({key: mean(r[key] for r in rows) for key in rows[0] if key not in (*row, "seed")})
            means.append(row)
    geo.save(output/"means.csv", means)
    decision["arms"] = runs[0]
    decision["selected"] = runs[0][2 if decision["pass_all"] else 0]
    (output/"decision.json").write_text(json.dumps(decision, indent=2, allow_nan=False)+"\n")
    return decision


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefixes", nargs=3, required=True, help="Reference, control, treatment without -SEED")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(compare(args.prefixes, args.output))
