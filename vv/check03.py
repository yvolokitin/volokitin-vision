"""Audit the published CSVs against one another and export location-level summaries."""
import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path

import numpy as np

from .manifest03 import read, validate
from .metrics03 import REASONS, metrics
from .study03 import write_csv
from .windows03 import LABELS


def rows(path):
    with path.open(encoding="utf-8") as file:
        yield from csv.DictReader(file)


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def check(inputs, run):
    frames = {f["id"]: f for f in validate(inputs, read(inputs / "manifest.json"))}
    methods = read(run / "report.json")["methods"]
    thresholds = read(run / "thresholds.json")
    eval_ids = {i for i, f in frames.items() if f["split"] == "evaluation"}
    require(set(thresholds["validation_ids"]) == {i for i,f in frames.items() if f["split"] == "validation"},
            "Incorrect calibration partition")
    misses, durations, counts = defaultdict(dict), defaultdict(list), defaultdict(Counter)
    details, totals, seen = defaultdict(Counter), defaultdict(Counter), set()
    for r in rows(run / "misses.csv"):
        key, i, j = r["method"], int(r["id"]), int(r["gt_index"])
        f = frames[i]
        require(f["split"] == r["split"] and 0 <= j < len(f["boxes"])
                and f["boxes"][j] == [float(r[k]) for k in ("x","y","w","h")], "Mismatched FN box")
        require(j not in misses[key,i] and r["reason"] in REASONS, "Duplicate or invalid FN")
        misses[key,i][j] = r["reason"]
        details[r["split"],key][r["detail"]] += 1
    for r in rows(run / "timings.csv"):
        i = int(r["id"])
        require(i in eval_ids and float(r["ms"]) > 0, "Invalid timing")
        durations[r["method"],i].append(float(r["ms"]))
    for r in rows(run / "frames.csv"):
        key, i = r["method"], int(r["id"])
        f = frames[i]
        require((key,i) not in seen and r["split"] == f["split"] and r["group"] == f["group"]
                and float(r["threshold"]) == thresholds["thresholds"][key], "Mismatched method or frame")
        seen.add((key,i))
        c = Counter(misses[key,i].values())
        require(len(f["boxes"]) == int(r["tp"]) + int(r["fn"]) and sum(c.values()) == int(r["fn"])
                and all(int(r["fn_"+k]) == c[k] for k in REASONS), "Mismatched FN counts")
        c.update({k: int(r[k]) for k in ("tp","fp","fn","calls")})
        c["frames"] = 1
        counts[r["split"],key,r["group"]].update(c)
        totals[r["split"],key].update(c)
    require(seen == {(k,i) for i in frames for k in LABELS}, "Unpaired comparisons")
    require(set(durations) == {(k,i) for i in eval_ids for k in LABELS} and
            all(len(x) == thresholds["config"]["repeats"] for x in durations.values()), "Incomplete timings")
    for (split, key), c in totals.items():
        require(all(c[field] == methods[key][split][field] for field in ("tp","fp","fn")),
                "Incorrect pooled operating point")
    for key in LABELS:
        ms = np.array([np.mean(durations[key,i]) for i in sorted(eval_ids)])
        timings = [ms.mean(), np.median(ms), np.percentile(ms,95), 1000/ms.mean()]
        require(np.allclose(timings, [methods[key]["evaluation"][k] for k in
                                      ("mean_ms","median_ms","p95_ms","fps")]), "Incorrect latency summary")
    groups = []
    for (split, key, group), c in sorted(counts.items()):
        groups.append(dict(split=split, method=key, group=group, frames=c["frames"],
                           mean_calls=c["calls"]/c["frames"], **metrics([c["tp"],c["fp"],c["fn"]]),
                           **{k:c[k] for k in REASONS}))
    summary = []
    for (split, key), c in sorted(totals.items()):
        summary.append(dict(split=split, method=key, frames=c["frames"], gt=c["tp"]+c["fn"],
                            **metrics([c["tp"],c["fp"],c["fn"]]), **{k:c[k] for k in REASONS},
                            **{k: details[split,key][k] for k in ("nms","seam","support","one_to_one")}))
    return groups, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--export", action="store_true", help="Write new groups.csv and reasons.csv")
    args = parser.parse_args()
    groups, summary = check(args.inputs, args.run)
    if args.export:
        write_csv(args.run / "groups.csv", groups)
        write_csv(args.run / "reasons.csv", summary)
    print("Paired comparisons, splits, misses and timings verified.")
