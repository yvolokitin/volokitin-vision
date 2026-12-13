"""Aggregate Pilot 04 records offline. No inference, tuning or image access.

A mode is one (cohort, method, batch). Only 3 complete passes enter summaries.
Quality, plans and budget refer to repeat 1. Timing statistics are computed over
per-frame means. Repeat-specific quality and timings are also kept separately.
"""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

import numpy as np

from .compare import assignments

REPEATS = (1, 2, 3)
METHODS = ("grid", "fixed", "six", "pilot02", "pilot04")
CONTROLS = ("pilot02_strict", "pilot04_strict", "grid_support", "six_support")
MODES = ([("pilot01", k, b) for b in (1, 2, 4, 8, 15) for k in ("grid", "pilot02")] +
         [("evaluation", k, b) for b in (1, 8) for k in METHODS + (CONTROLS if b == 1 else ())])
# Direction: reference first. The ordinary grid is always the headline reference.
PAIRS = ([("grid", k) for k in METHODS[1:] + CONTROLS] +
         [(base, k) for base in ("six", "fixed")
          for k in ("pilot02", "pilot04", "pilot02_strict", "pilot04_strict")] +
         [("pilot02", "pilot04"), ("pilot02_strict", "pilot04_strict"),
          ("pilot02_strict", "pilot02"), ("pilot04_strict", "pilot04"),
          ("six", "six_support"), ("grid_support", "six_support"),
          ("grid_support", "pilot02"), ("grid_support", "pilot04"),
          ("six_support", "pilot02"), ("six_support", "pilot04")])

KEY = "cohort method batch "
STATS = ("frames gt tp fp fn precision recall windows calls total_windows total_calls "
         "mean_ms median_ms p95_ms fps speedup delta_precision_pp delta_recall_pp meets_goal")
CHANGE = ("gained lost delta_tp delta_fp fp_added fp_removed plan_changed output_changed "
          "outside_atol assignment_changed gt_set_changed fp_count_changed fp_output_changed")
CHECK = KEY + "repeat check base base_batch base_repeat branch "
CAUSES = "outside cut detector threshold filter nms seam support one_to_one"
COLUMNS = {
    "partial": KEY + "records expected missing",
    "timings": KEY + "id repeat position group branch ms windows calls batches tile tp fp fn gt",
    "frames": KEY + "id group branch gt tp fp fn precision recall windows calls tile origins batches mean_ms",
    "summary": KEY + STATS + " repeat_gt_changed repeat_fp_count_changed repeat_output_changed",
    "repeats": KEY + "repeat " + STATS,
    "selected": KEY + "grid_batch " + STATS,
    "groups": KEY + "group branch " + STATS,
    "paired": KEY + "base group branch frames gt both neither delta_ms delta_precision_pp "
                    "delta_recall_pp speedup " + CHANGE,
    "paired_frames": KEY + "base group branch id delta_ms " + CHANGE,
    "transitions": KEY + "base group branch id gt_index change frozen89 miss_method reason detail",
    "consistency": CHECK + "frames " + CHANGE,
    "consistency_changes": CHECK + "id group gained_ids lost_ids " + CHANGE,
    "frozen25": "group branch frames gt grid_tp grid_fp pilot02_tp pilot02_fp grid_only "
                "pilot02_only threshold detector filter nms seam support one_to_one outside cut",
    "recovery89": KEY + "id gt_index group reason detail found current_reason current_detail",
    "reasons": KEY + "group branch scope frames observations missed unknown " + CAUSES,
    "recovery": KEY + "group weak_frames original89 recovered89 other_gains_vs_frozen02 "
                      "lost_vs_frozen02 delta_fp_vs_frozen02 threshold detector filter nms seam support one_to_one",
}


def dump(obj):
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def write(run, name, rows):
    path = run / f"{name}.csv"
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, COLUMNS[name].split(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def index(rows):
    by_id = {r["id"]: r for r in rows}
    if len(by_id) != len(rows):
        raise ValueError("Duplicate frame IDs")
    return by_id


def counts(tp, fp, fn):
    return dict(gt=tp+fn, tp=tp, fp=fp, fn=fn, precision=tp/max(1, tp+fp), recall=tp/max(1, tp+fn))


def attach_matches(row, gt):
    detections = row["detections"]
    ids = tuple(d[-1] for d in detections)
    hits = {i for i in ids if i >= 0}
    fp = ids.count(-1)
    if (any(type(i) is not int or not -1 <= i < gt for i in ids) or
            len(hits) + fp != len(ids)):
        raise ValueError(f"Invalid one-to-one assignments on {row['id']}")
    metrics = counts(len(hits), fp, gt-len(hits))
    if any(row.get(k, metrics[k]) != metrics[k] for k in ("gt", "tp", "fp", "fn")):
        raise ValueError(f"Record and assignments disagree on {row['id']}")
    row.update(metrics, hits=hits, ids=ids, false=[d[:5] for d in detections if d[-1] == -1])
    return row


def reference(inputs, sources):
    """Identify the *original* 89 by (frame, GT index), never by net TP."""
    ref = index(json.loads((inputs / "frozen25.json").read_bytes())["frames"])
    if ref.keys() != sources.keys():
        raise ValueError("Frozen cohort differs from evaluation cohort")
    ledger = {}
    with (inputs / "frozen25-misses.csv").open(encoding="utf-8") as file:
        for r in csv.DictReader(file):
            if r["method"] == "pilot02":
                key = int(r["id"]), int(r["gt_index"])
                if key in ledger or sources[key[0]]["boxes"][key[1]] != [float(r[c]) for c in "xywh"]:
                    raise ValueError(f"Invalid frozen FN {key}")
                ledger[key] = r["reason"], r["detail"]
    grid, pilot = {}, {}
    for i, f in ref.items():
        if any(f[k] != sources[i][k] for k in ("boxes", "group")):
            raise ValueError(f"Frozen GT or group changed: {i}")
        branch = "weak" if f["results"]["pilot02"]["tile"] == 1536 else "strong"
        for k, table in (("grid", grid), ("pilot02", pilot)):
            row = dict(f["results"][k], id=i, group=f["group"], branch=branch)
            table[i] = attach_matches(row, len(f["boxes"]))
    original = {(i, j): ledger[i, j] for i in pilot if pilot[i]["branch"] == "weak"
                for j in sorted(grid[i]["hits"] - pilot[i]["hits"])}
    return {"grid": grid, "pilot02": pilot}, original


def read_modes(run, sources, ref, tables):
    records = defaultdict(lambda: {r: {} for r in REPEATS})
    for cohort in ("pilot01", "evaluation"):
        for path in sorted((run / "records" / cohort).glob("*.json")):
            row = json.loads(path.read_bytes())
            key = row["cohort"], row["method"], row["batch"]
            i, rep = row["id"], row["repeat"]
            if (cohort != row["cohort"] or key not in MODES or i not in sources[cohort]
                    or rep not in REPEATS or i in records[key][rep]):
                raise ValueError(f"Unexpected or duplicate observation {path}")
            src = sources[cohort][i]
            if src["group"] != row["group"] or (cohort == "evaluation" and
                    ref["pilot02"][i]["branch"] != row["branch"]):
                raise ValueError(f"Grouping differs from manifest or original branch: {path}")
            n, b = len(row["origins"]), key[-1]
            sizes = [min(n-offset, b) for offset in range(0, n, b)]
            if (not n or n != row["windows"] or row["calls"] != len(sizes) or row["batches"] != sizes
                    or not math.isfinite(row["ms"]) or row["ms"] <= 0):
                raise ValueError(f"Invalid timing or batch accounting {path}")
            records[key][rep][i] = attach_matches(row, len(src["boxes"]))
            tables["timings"].append(project(row, "timings"))
    complete = {}
    for key in MODES:
        ids = sources[key[0]].keys()
        reps = records[key]
        missing = {rep: sorted(ids - rows.keys()) for rep, rows in reps.items()}
        if any(missing.values()):
            tables["partial"].append(dict(mode(key), records=sum(map(len, reps.values())),
                                          expected=len(ids)*len(REPEATS), missing=dump(missing)))
        elif ids:
            complete[key] = reps
    return complete


def mode(key):
    return dict(zip(KEY.split(), key, strict=True))


def project(row, name):
    return {k: dump(row[k]) if k in ("batches", "origins") else row[k] for k in COLUMNS[name].split()}


def slices(rows, *, include_empty=False):
    """Use manifest groups and the original branch, including their intersections."""
    for group in ["all", *sorted({r["group"] for r in rows.values()})]:
        for branch in ("all", "weak", "strong"):
            ids = [i for i, r in rows.items() if (group == "all" or r["group"] == group)
                   and (branch == "all" or r["branch"] == branch)]
            if ids or include_empty:
                yield dict(group=group, branch=branch), ids


def pool(rows, ids):
    result = counts(*(sum(rows[i][k] for i in ids) for k in ("tp", "fp", "fn")))
    ms = [rows[i]["ms"] for i in ids]
    result.update(frames=len(ms), mean_ms=fmean(ms), median_ms=float(np.median(ms)),
                  p95_ms=float(np.percentile(ms, 95)), fps=1000/fmean(ms))
    for k in ("windows", "calls"):
        total = sum(rows[i][k] for i in ids)
        result["total_"+k] = total
        result[k] = total/len(ids)
    return result


def relative(now, base):
    if base is None:
        return dict(speedup=None, delta_precision_pp=None, delta_recall_pp=None, meets_goal=None)
    speed = base["mean_ms"]/now["mean_ms"]
    dp = 100*(now["precision"]-base["precision"])
    dr = 100*(now["recall"]-base["recall"])
    # Integer cross-products keep exact percentage-point boundaries inclusive.
    p, q = (max(1, r["tp"]+r["fp"]) for r in (now, base))
    goal = (speed >= 2 and 100*abs(now["tp"]*q-base["tp"]*p) <= p*q
            and 100*(now["tp"]-base["tp"]) >= -2*now["gt"])
    return dict(speedup=speed, delta_precision_pp=dp, delta_recall_pp=dr, meets_goal=goal)


def summarize(rows, grid, ids):
    stats = pool(rows, ids)
    return dict(stats, **relative(stats, pool(grid, ids) if grid else None))


def compare(before, after):
    """FP additions/removals are spatial diagnostics, not persistent identities.

    Greedily match new FPs in score order to old FPs at IoU >= .5. The net
    difference in FP counts does not depend on this convention.
    """
    old, new = before["false"], after["false"]
    common = len(old)
    if old != new:
        xywh = [[x, y, x2-x, y2-y] for x, y, x2, y2, _ in old]
        common = int((assignments(np.asarray(new).reshape(-1, 5), xywh) >= 0).sum())
    a, b = before["detections"], after["detections"]
    outside = a != b and (len(a) != len(b) or not np.allclose(a, b, atol=1e-4, rtol=0))
    return dict(gained=len(after["hits"]-before["hits"]), lost=len(before["hits"]-after["hits"]),
                delta_tp=after["tp"]-before["tp"], delta_fp=len(new)-len(old),
                fp_added=len(new)-common, fp_removed=len(old)-common,
                plan_changed=int(any(before[k] != after[k] for k in ("tile", "origins"))),
                output_changed=int(a != b), outside_atol=int(outside),
                assignment_changed=int(before["ids"] != after["ids"]),
                gt_set_changed=int(before["hits"] != after["hits"]),
                fp_count_changed=int(len(old) != len(new)), fp_output_changed=int(old != new))


def changes(before, after):
    if before.keys() != after.keys():
        raise ValueError("Unpaired IDs")
    return {i: compare(before[i], after[i]) for i in before}


def total(changes, ids):
    return {k: sum(changes[i][k] for i in ids) for k in CHANGE.split()}


def check(tables, before, after, key, rep, kind, base, batch, base_rep, branch="all"):
    diff = changes(before, after)
    ids = [i for i in after if branch == "all" or after[i]["branch"] == branch]
    tag = dict(mode(key), repeat=rep, check=kind, base=base, base_batch=batch,
               base_repeat=base_rep, branch=branch)
    tables["consistency"].append(dict(tag, frames=len(ids), **total(diff, ids)))
    for i in ids:
        if diff[i]["output_changed"] or diff[i]["plan_changed"]:
            a, b = before[i]["hits"], after[i]["hits"]
            tables["consistency_changes"].append(dict(tag, id=i, group=after[i]["group"], **diff[i],
                                                       gained_ids=dump(sorted(b-a)), lost_ids=dump(sorted(a-b))))


def consistency(tables, modes, ref):
    for key, reps in modes.items():
        cohort, k, b = key
        for rep, rows in reps.items():
            if rep != 1:
                check(tables, reps[1], rows, key, rep, "repeat", k, b, 1)
            if b != 1 and (cohort, k, 1) in modes:
                check(tables, modes[cohort, k, 1][rep], rows, key, rep, "batch", k, 1, rep)
            if cohort == "evaluation":
                if b == 1 and k in ref:
                    check(tables, ref[k], rows, key, rep, "frozen25", k, 1, None)
                if k in ("pilot04", "pilot04_strict"):
                    base = k.replace("04", "02")
                    if (cohort, base, b) in modes:
                        check(tables, modes[cohort, base, b][rep], rows, key, rep, "strong",
                              base, b, rep, "strong")


def aggregate(tables, modes):
    means = {key: {i: dict(r, ms=fmean(rep[i]["ms"] for rep in reps.values()))
                   for i, r in reps[1].items()} for key, reps in modes.items()}
    for key, rows in means.items():
        cohort, k, b = key
        grid = cohort, "grid", b
        tag = mode(key)
        for rep, raw in modes[key].items():
            stats = summarize(raw, modes.get(grid, {}).get(rep), list(rows))
            tables["repeats"].append(dict(tag, repeat=rep, **stats))
        for row in rows.values():
            tables["frames"].append(project(dict(row, mean_ms=row["ms"]), "frames"))
        def changed(field):
            return sum(any(r[field] != rep[i][field] for rep in modes[key].values())
                       for i, r in rows.items())
        stats = summarize(rows, means.get(grid), list(rows))
        tables["summary"].append(dict(tag, **stats, repeat_gt_changed=changed("hits"),
                                      repeat_fp_count_changed=changed("fp"),
                                      repeat_output_changed=changed("detections")))
        if cohort == "evaluation":
            for labels, ids in slices(rows):
                if labels != dict(group="all", branch="all"):
                    tables["groups"].append(dict(tag, **labels, **summarize(rows, means.get(grid), ids)))
    return means


def selection(run, tables, modes, source):
    """Apply a validation-only lock. Never fill gaps using evaluation latency."""
    path = run / "selection.json"
    if not path.exists():
        return
    lock = json.loads(path.read_bytes())
    chosen = lock["selected"]
    if not chosen:
        return
    config = json.loads((run / "config.json").read_bytes())
    ids = lock["validation_ids"]
    if (ids != config["validation_selection"] or len(set(ids)) != 12
            or not set(ids) <= index(source["validation"]).keys()
            or set(ids) & index(source["evaluation"]).keys()
            or set(chosen) != set(METHODS) or not set(chosen.values()) <= {1, 8}):
        raise ValueError("Invalid validation batch lock")
    grid = modes.get(("evaluation", "grid", chosen["grid"]))
    if not grid:
        return
    for method in METHODS:
        key = "evaluation", method, chosen[method]
        if key in modes:
            stats = summarize(modes[key], grid, list(grid))
            tables["selected"].append(dict(mode(key), grid_batch=chosen["grid"], **stats))


def reasons(run, tables, modes, original):
    """Join only repeat 1. Never infer a cause when the audit is incomplete."""
    for rows in modes.values():
        for r in rows.values():
            r["causes"] = {}
    path = run / "misses.csv"
    if path.exists():
        with path.open(encoding="utf-8") as file:
            for miss in csv.DictReader(file):
                key = miss["cohort"], miss["method"], int(miss["batch"])
                if key not in modes or int(miss["repeat"]) != 1:
                    continue
                i, j = int(miss["id"]), int(miss["gt_index"])
                r = modes[key][i]
                if j in r["hits"] or j in r["causes"] or not 0 <= j < r["gt"]:
                    raise ValueError(f"Incorrect or duplicate measured FN: {key} {i} {j}")
                r["causes"][j] = miss["reason"], miss["detail"]
    frozen_only = defaultdict(set)
    for i, j in original:
        frozen_only[i].add(j)
    for key, rows in modes.items():
        cohort, k, b = key
        scopes = {"all": {i: range(r["gt"]) for i,r in rows.items()}}
        if cohort == "evaluation":
            scopes["frozen89"] = frozen_only
            baseline = "pilot02_strict" if k.endswith("_strict") else "pilot02"
            for base in ("grid", baseline):
                if base != k and (cohort, base, b) in modes:
                    scopes[base+"_hits"] = {i:r["hits"] for i,r in modes[cohort, base, b].items()}
        for labels, ids in slices(rows):
            for scope, included in scopes.items():
                if scope == "frozen89" and labels["branch"] != "weak":
                    continue
                observations = sum(len(included[i]) for i in ids)
                failures = [rows[i]["causes"].get(j, ("unknown", ""))
                            for i in ids for j in included[i] if j not in rows[i]["hits"]]
                c = Counter(reason for reason, _ in failures)
                c.update(detail for reason, detail in failures if reason == "filter")
                known = sum(c[f] for f in ("outside", "cut", "detector", "threshold", "filter"))
                tables["reasons"].append(dict(mode(key), **labels, scope=scope, frames=len(ids),
                    observations=observations, missed=len(failures), unknown=len(failures)-known,
                    **{f:c[f] for f in CAUSES.split()}))


def paired(tables, modes, original):
    for key, after in modes.items():
        cohort, k, b = key
        if cohort != "evaluation":
            continue
        for base, method in PAIRS:
            if k != method or (cohort, base, b) not in modes:
                continue
            before = modes[cohort, base, b]
            tag = dict(mode(key), base=base)
            diff = changes(before, after)
            for i, r in after.items():
                frame = dict(tag, id=i, group=r["group"], branch=r["branch"])
                tables["paired_frames"].append(dict(frame, delta_ms=r["ms"]-before[i]["ms"], **diff[i]))
                for j in sorted(r["hits"] ^ before[i]["hits"]):
                    change = "gained" if j in r["hits"] else "lost"
                    missed = before[i] if change == "gained" else r
                    reason, detail = missed["causes"].get(j, (None, None))
                    tables["transitions"].append(dict(frame, gt_index=j, change=change, frozen89=(i,j) in original,
                                                     miss_method=missed["method"], reason=reason, detail=detail))
            for labels, ids in slices(after):
                left, right = pool(before, ids), pool(after, ids)
                rel = relative(right, left)
                rel.pop("meets_goal")
                delta = total(diff, ids)
                both = left["tp"] - delta["lost"]
                neither = left["gt"] - left["tp"] - delta["gained"]
                tables["paired"].append(dict(tag, **labels, frames=len(ids), gt=left["gt"], both=both,
                                             neither=neither, delta_ms=right["mean_ms"]-left["mean_ms"],
                                             **rel, **delta))


def frozen(tables, modes, ref, original):
    grid, pilot = ref["grid"], ref["pilot02"]
    for labels, ids in slices(pilot, include_empty=True):
        only = [(i,j) for i in ids for j in grid[i]["hits"] - pilot[i]["hits"]]
        reasons = Counter(value for key in only if key in original for value in original[key])
        row = dict(labels, frames=len(ids), gt=sum(pilot[i]["gt"] for i in ids), grid_only=len(only),
                   pilot02_only=sum(len(pilot[i]["hits"] - grid[i]["hits"]) for i in ids))
        for name, records in ref.items():
            for field in ("tp", "fp"):
                row[name+"_"+field] = sum(records[i][field] for i in ids)
        # Reason counts refer only to the 89 original weak-branch misses.
        for field in "threshold detector filter nms seam support one_to_one outside cut".split():
            row[field] = reasons[field] if labels["branch"] == "weak" else None
        tables["frozen25"].append(row)
        if labels["branch"] != "weak":
            continue
        for key, rows in modes.items():
            if key[0] != "evaluation":
                continue
            found = 0
            details = Counter()
            for i,j in only:
                reason, detail = original[i,j]
                hit = j in rows[i]["hits"]
                if labels["group"] == "all":
                    current, sub = rows[i]["causes"].get(j, (None, None))
                    tables["recovery89"].append(dict(mode(key), id=i, gt_index=j, group=pilot[i]["group"],
                                                     reason=reason, detail=detail, found=hit,
                                                     current_reason=current, current_detail=sub))
                if hit:
                    found += 1
                    details.update((reason, detail))
            tables["recovery"].append(dict(mode(key), group=labels["group"], weak_frames=len(ids),
                original89=len(only), recovered89=found,
                other_gains_vs_frozen02=sum(len(rows[i]["hits"] - pilot[i]["hits"]) for i in ids)-found,
                lost_vs_frozen02=sum(len(pilot[i]["hits"] - rows[i]["hits"]) for i in ids),
                delta_fp_vs_frozen02=sum(rows[i]["fp"] - pilot[i]["fp"] for i in ids),
                **{f:details[f] for f in "threshold detector filter nms seam support one_to_one".split()}))


def analyze(run):
    inputs = run / "inputs"
    source = json.loads((inputs / "frames.json").read_bytes())
    sources = {c: index(source[c]) for c in ("evaluation", "pilot01")}
    ref, original = reference(inputs, sources["evaluation"])
    tables = {name: [] for name in COLUMNS}
    modes = read_modes(run, sources, ref, tables)
    consistency(tables, modes, ref)
    means = aggregate(tables, modes)
    selection(run, tables, means, source)
    reasons(run, tables, means, original)
    paired(tables, means, original)
    frozen(tables, means, ref, original)
    for name, rows in tables.items():
        write(run, name, rows)
    return tables


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    tables = analyze(parser.parse_args().run)
    print("Complete modes:", len(tables["summary"]), "Incomplete:", len(tables["partial"]))
    print("Frozen25:", next(r for r in tables["frozen25"] if r["group"] == "all" and r["branch"] == "weak"))
