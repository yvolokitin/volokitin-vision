"""Offline summaries for the three independently measured series in Pilot 04b.

A method and batch may recur in a later series. Their records, control timings
and comparisons must stay separate. Old Pilot 04 detections are read solely
for consistency checks, never for timing or evaluation quality.
"""
import argparse
import csv
from itertools import combinations
import json
import math
import os
from pathlib import Path
from statistics import fmean

from . import analysis04 as previous

KEY = "series method batch "
PAIR = KEY + "base_series base base_batch "
CHECK = PAIR + "check repeat base_repeat "
REL = "speedup delta_precision_pp delta_recall_pp frames_2x meets_goal"
SUMMARY = KEY + "frames gt tp fp fn precision recall mean_ms median_ms p95_ms fps " \
                "windows calls total_windows total_calls " + REL
TIME = KEY + "id group repeat position ms gt tp fp fn tile batches windows calls"
IMPACT = "removed removed_tp removed_fp nonweak_removed rematched fp_to_tp tp_to_fp not_subsequence"
COLUMNS = {
    "summary": SUMMARY + " frames_2x_grid15",
    "groups": SUMMARY + " scope group frames_2x_grid15",
    "repeats": SUMMARY + " repeat",
    "selected": SUMMARY + " grid_batch",
    "frames": KEY + "id group gt tp fp fn precision recall mean_ms tile origins batches windows calls",
    "timings": TIME,
    "validation_timings": TIME,
    "partial": KEY + "records expected missing",
    "paired": PAIR + "scope group frames gt both neither delta_ms " + REL + " " + previous.CHANGE,
    "paired_frames": PAIR + "id group delta_ms " + previous.CHANGE,
    "transitions": PAIR + "id group gt_index change",
    "consistency": CHECK + "frames " + previous.CHANGE,
    "consistency_changes": CHECK + "id group gained_ids lost_ids " + previous.CHANGE,
    "edge_impact": PAIR + "repeat scope group frames " + IMPACT,
}
GRID = ("main", "grid", 8)
GRID15 = ("main", "grid", 15)
GRID_BASES = {GRID, GRID15, ("main", "grid_support", 8), ("main", "grid_support", 15)}


def read(path):
    return json.loads(path.read_bytes())


def publish(run, tables):
    for name, rows in tables.items():
        dest = run / f"{name}.csv"
        temp = dest.with_suffix(".csv.tmp")
        with temp.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, COLUMNS[name].split(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        temp.replace(dest)


def tag(key, base=None):
    info = dict(zip(KEY.split(), key, strict=True))
    if base:
        info.update(base_series=base[0], base=base[1], base_batch=base[2])
    return info


def project(row, name):
    return {k: previous.dump(row[k]) if k in ("batches", "origins") else row[k]
            for k in COLUMNS[name].split()}


def load_records(run, cfg, source, tables):
    if cfg["repeats"] != 3 or cfg["quality_repeat"] != 1 or tuple(cfg["comparison_base"]) != GRID:
        raise ValueError("Unexpected protocol")
    complete = {}
    for series, modes in {**cfg["series"], "validation": cfg["series"]["main"]}.items():
        validation = series == "validation"
        frames = source["validation" if validation else "evaluation"]
        expected = set(cfg["validation_selection"]) if validation else set(frames)
        records = {(series, method, batch): {r:{} for r in previous.REPEATS} for method, batch in modes}
        for path in sorted((run / "records" / series).glob("*.json")):
            row = read(path)
            key = row["series"], row["method"], row["batch"]
            i, rep = row["id"], row["repeat"]
            if (key not in records or i not in expected or rep not in previous.REPEATS
                    or i in records[key][rep] or row["group"] != frames[i]["group"]):
                raise ValueError(f"Unexpected or duplicate measurement {path}")
            n, b = len(row["origins"]), key[-1]
            sizes = [min(n-offset, b) for offset in range(0, n, b)]
            if (not n or n != row["windows"] or row["calls"] != len(sizes) or row["batches"] != sizes
                    or not math.isfinite(row["ms"]) or row["ms"] <= 0):
                raise ValueError(f"Invalid timing or batch accounting {path}")
            records[key][rep][i] = previous.attach_matches(row, len(frames[i]["boxes"]))
            table = "validation_timings" if validation else "timings"
            tables[table].append(project(row, table))
        if validation:
            continue
        for key, reps in records.items():
            missing = {r:sorted(expected-rows.keys()) for r,rows in reps.items()}
            if any(missing.values()):
                tables["partial"].append(dict(tag(key), records=sum(map(len, reps.values())),
                    expected=len(expected)*len(reps), missing=previous.dump(missing)))
            else:
                complete[key] = reps
    return complete


def subsets(frames):
    ids = sorted(frames)
    yield ("all", "all"), ids
    for group in sorted({r["group"] for r in frames.values()}):
        inside = [i for i in ids if frames[i]["group"] == group]
        yield ("group", group), inside
        if len(inside) < len(ids):
            yield ("leave_one_out", group), [i for i in ids if frames[i]["group"] != group]


def twice(rows, baseline, ids):
    if baseline is None:
        return None
    return sum(baseline[i]["ms"] >= 2*rows[i]["ms"] for i in ids)


def compare_time_and_quality(rows, baseline, ids, current, ref):
    return dict(previous.relative(current, ref), frames_2x=twice(rows, baseline, ids))


def aggregate(tables, modes, subsets):
    # Every mode contributes a single set of assignments. Raw repeated quality
    # remains accessible in repeats.csv even if only GT identities changed.
    means = {k:{i:dict(row, ms=fmean(rep[i]["ms"] for rep in reps.values()))
                for i,row in reps[1].items()} for k,reps in modes.items()}
    pools = {k:{s:previous.pool(rows, ids) for s,ids in subsets.items()} for k,rows in means.items()}
    for key, rows in means.items():
        for row in rows.values():
            tables["frames"].append(project(dict(row, mean_ms=row["ms"]), "frames"))
        for s, ids in subsets.items():
            values = pools[key][s]
            rel = compare_time_and_quality(rows, means.get(GRID), ids, values, pools.get(GRID, {}).get(s))
            main = dict(tag(key), **values, **rel, frames_2x_grid15=twice(rows, means.get(GRID15), ids))
            scope, group = s
            if scope == "all":
                tables["summary"].append(main)
            else:
                tables["groups"].append(dict(main, scope=scope, group=group))
        for r, raw in modes[key].items():
            baseline = modes.get(GRID, {}).get(r)
            all_ids = subsets["all", "all"]
            stats = previous.summarize(raw, baseline, all_ids)
            tables["repeats"].append(dict(tag(key), repeat=r, **stats, frames_2x=twice(raw, baseline, all_ids)))
    return means, pools


def selected(run, cfg, tables, means):
    path = run / "selection.json"
    if not path.exists():
        return
    lock = read(path)
    chosen = lock["selected"]
    if not chosen:
        return
    allowed = cfg["selection_candidates"]
    if (lock["validation_ids"] != cfg["validation_selection"] or set(allowed) != set(chosen)
            or any(b not in allowed[k] for k,b in chosen.items())):
        raise ValueError("Unexpected batch lock")
    for method, batch in chosen.items():
        scores = {int(b):ms for b, ms in lock["mean_ms"][method].items()}
        if (8 not in scores or not set(scores) <= set(allowed[method])
                or batch != min(scores, key=lambda b:(scores[b], b))):
            raise ValueError(f"Incorrect validation selection for {method}")
        for b, ref in scores.items():
            raw = [r["ms"] for r in tables["validation_timings"] if (r["method"],r["batch"]) == (method,b)]
            if len(raw) != len(lock["validation_ids"])*cfg["repeats"] or fmean(raw) != ref:
                raise ValueError(f"Incomplete or changed validation timings for {method}, B={b}")
    grid = means.get(("main", "grid", chosen["grid"]))
    if not grid:
        return
    ids = sorted(grid)
    for k in allowed:
        key = "main", k, chosen[k]
        if key in means:
            rows = means[key]
            stats = previous.summarize(rows, grid, ids)
            tables["selected"].append(dict(tag(key), grid_batch=chosen["grid"], **stats,
                                           frames_2x=twice(rows, grid, ids)))


def ordered_pairs(keys):
    """Earlier to later within series. Also expose all four full-grid controls."""
    for position, base in enumerate(keys):
        for j, key in enumerate(keys):
            if key != base and (base in GRID_BASES or (key[0] == base[0] and position < j)):
                yield base, key


def paired(tables, means, pools, subsets):
    for base,key in ordered_pairs(list(means)):
        prefix = tag(key, base)
        before, after = means[base], means[key]
        diff = previous.changes(before, after)
        for i,row in after.items():
            frame = dict(prefix, id=i, group=row["group"])
            tables["paired_frames"].append(dict(frame, delta_ms=row["ms"]-before[i]["ms"], **diff[i]))
            for j in sorted(before[i]["hits"] ^ row["hits"]):
                change = "gained" if j in row["hits"] else "lost"
                tables["transitions"].append(dict(frame, gt_index=j, change=change))
        for s, ids in subsets.items():
            left, right = pools[base][s], pools[key][s]
            rel = compare_time_and_quality(after, before, ids, right, left)
            delta = previous.total(diff, ids)
            tables["paired"].append(dict(prefix, scope=s[0], group=s[1], frames=len(ids),
                gt=left["gt"], both=left["tp"]-delta["lost"], neither=left["fn"]-delta["gained"],
                delta_ms=right["mean_ms"]-left["mean_ms"], **rel, **delta))


def removal(old, new):
    """Only call a box removed when the exact retained list is a subsequence.

    Compare coordinates and scores before consulting the reassigned GT IDs.
    A model discrepancy makes the frame unaccounted for in the removal counts.
    """
    retained = new["detections"]
    removed, rematched, j = [], [], 0
    for det in old["detections"]:
        if j < len(retained) and det[:5] == retained[j][:5]:
            if det[-1] != retained[j][-1]:
                rematched.append((det[-1], retained[j][-1]))
            j += 1
        else:
            removed.append(det)
    if j != len(retained):
        return {k:int(k == "not_subsequence") for k in IMPACT.split()}
    return dict(removed=len(removed), removed_tp=sum(d[-1] >= 0 for d in removed),
                removed_fp=sum(d[-1] == -1 for d in removed),
                nonweak_removed=sum(not .15 < d[4] <= .25 for d in removed),
                rematched=len(rematched), fp_to_tp=sum(a == -1 for a,b in rematched),
                tp_to_fp=sum(b == -1 for a,b in rematched), not_subsequence=0)


def edge_impact(tables, modes, subsets):
    for key, reps in modes.items():
        series, method, b = key
        base = series, method.removesuffix("_edge"), b
        if series != "edge" or base == key or base not in modes:
            continue
        for r, rows in reps.items():
            impacts = {i:removal(modes[base][r][i], row) for i,row in rows.items()}
            for (scope, group),ids in subsets.items():
                counts = {k:sum(impacts[i][k] for i in ids) for k in IMPACT.split()}
                tables["edge_impact"].append(dict(tag(key, base), repeat=r, scope=scope, group=group,
                                                  frames=len(ids), **counts))


def check(tables, kind, before, after, key, base, rep, base_rep):
    prefix = dict(tag(key, base), check=kind, repeat=rep, base_repeat=base_rep)
    diff = previous.changes(before, after)
    tables["consistency"].append(dict(prefix, frames=len(after), **previous.total(diff, list(after))))
    for i, d in diff.items():
        if d["output_changed"] or d["plan_changed"]:
            a, b = before[i]["hits"], after[i]["hits"]
            tables["consistency_changes"].append(dict(prefix, id=i, group=after[i]["group"],
                gained_ids=previous.dump(sorted(b-a)), lost_ids=previous.dump(sorted(a-b)), **d))


def consistency(tables, modes, historic, frames):
    for key, reps in modes.items():
        series, method, batch = key
        for r, rows in reps.items():
            if r != 1:
                check(tables, "repeat", reps[1], rows, key, key, r, 1)
            if batch == 15:
                base = series, method, 8
                if base in modes:
                    check(tables, "batch", modes[base][r], rows, key, base, r, r)
            if method.endswith("_thread"):
                base = series, method.removesuffix("_thread"), batch
                if base in modes:
                    check(tables, "thread", modes[base][r], rows, key, base, r, r)
    for base,key in combinations(modes, 2):
        if base[0] != key[0] and base[1:] == key[1:]:
            for r in previous.REPEATS:
                check(tables, "control", modes[base][r], modes[key][r], key, base, r, r)
    # Historical timing is deliberately discarded. Match the entire individual
    # repeat, including detection order and assignment indices, at the same B.
    for method in ("grid", "fixed", "six", "pilot04"):
        comparable = [k for k in modes if k[1:] == (method, 8)]
        if not comparable:
            continue
        for r in previous.REPEATS:
            old = {}
            for i, src in frames.items():
                path = historic / "records/evaluation" / f"{i:05}-{method}-b8-r{r}.json"
                row = read(path)
                if (row["id"],row["group"],row["method"],row["batch"],row["repeat"]) != (
                        i,src["group"],method,8,r):
                    raise ValueError(f"Mismatched Pilot 04 reference {path}")
                old[i] = previous.attach_matches(row, len(src["boxes"]))
            for key in comparable:
                check(tables, "pilot04", old, modes[key][r], key, ("pilot04",method,8), r, r)


def analyze(run, historic=None):
    run = Path(run).resolve()
    if historic is None:
        historic = Path(os.environ.get("BASE", run.parents[1] / "pilot04/20261212T234025Z-m4"))
    cfg = read(run / "config.json")
    raw = read(run / "inputs/frames.json")
    sources = {k:previous.index(raw[k]) for k in ("evaluation", "validation")}
    frames = sources["evaluation"]
    if set(frames) & sources["validation"].keys():
        raise ValueError("Overlapping validation and evaluation IDs")
    tables = {name:[] for name in COLUMNS}
    groups = dict(subsets(frames))
    modes = load_records(run, cfg, sources, tables)
    means, pools = aggregate(tables, modes, groups)
    selected(run, cfg, tables, means)
    paired(tables, means, pools, groups)
    edge_impact(tables, modes, groups)
    consistency(tables, modes, historic, frames)
    publish(run, tables)
    return tables


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    results = analyze(parser.parse_args().run)
    print("Complete modes", len(results["summary"]), "Incomplete", len(results["partial"]))
    print("Thread comparisons with output or plan differences",
          sum(r["check"] == "thread" and (r["output_changed"] or r["plan_changed"]) > 0
              for r in results["consistency"]))
