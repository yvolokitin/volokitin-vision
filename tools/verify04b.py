"""Offline verifier for Pilot 04b. Read-only, CPU only, no vv or model imports.

Use the standalone Pilot 04 verifier's matcher and summary arithmetic, independently
of inference and CSV generation. All reference timings are excluded from metrics.
"""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import fmean

import numpy as np

if __package__:
    from . import verify04 as core
else:
    import verify04 as core

check, fields, load = core.check, core.verify_fields, core.load
REPS = (1, 2, 3)
MAIN = ("grid", "grid_support", "fixed", "fixed_support", "six", "six_support",
        "pilot04_strict", "pilot04")
SERIES = {
    "main": [(m, 8) for m in MAIN] + [("grid", 15), ("grid_support", 15)],
    "edge": [(m + s, 8) for m in ("grid_support", "fixed_support", "six_support", "pilot04")
             for s in ("", "_edge")],
    "thread": [("six_support" + s, 8) for s in ("", "_thread", "_edge", "_edge_thread")],
}
REFERENCE = ("main", "grid", 8)
HISTORICAL = ("grid", "fixed", "six", "pilot04")


def registered_inputs(run):
    for line in (run / "protocol.sha256").read_text().splitlines():
        expected, filename = line.split("  ", 1)
        check(hashlib.sha256((run / filename).read_bytes()).hexdigest() == expected, filename, "protocol checksum")
    folder = run / "inputs"
    hashes = {name: sha for sha, name in (s.split("  ", 1) for s in
              (folder / "pilot04.sha256").read_text().splitlines())}
    for path in ("frames.json", "order.json", "pilot04.json"):
        key = "config.json" if path == "pilot04.json" else "inputs/" + path
        check(hashlib.sha256((folder / path).read_bytes()).hexdigest() == hashes[key], path, "parent checksum")
    cfg = load(run / "config.json")
    parent = load(folder / "pilot04.json")
    check({s: list(map(tuple, values)) for s, values in cfg["series"].items()} == SERIES,
          "unexpected schedule")
    fields(cfg, "configuration", seed=42, repeats=3, threshold=.25, floor=.15, gate=.05, gate_size=3,
           nms_iou=.5, iou=.5, band_px=4, resolution=512, quality_repeat=1, comparison_base=list(REFERENCE),
           warmup=parent["warmup"], validation_selection=parent["validation_selection"])
    check(cfg["selection_candidates"] == {m: [8, 15] if m in MAIN[:2] else [8] for m in MAIN},
          "selection candidate set changed")
    order = load(folder / "order.json")
    data = load(folder / "frames.json")
    frames = {}
    for split, expected in (("evaluation", 175), ("validation", 126)):
        source = frames[split] = {r["id"]: r for r in data[split]}
        check(len(data[split]) == len(source) == expected
              and order[split] == np.random.default_rng(42).permutation(list(source)).tolist(), split, "roster")
    pool = frames["evaluation"]
    check(sum(len(f["boxes"]) for f in pool.values()) == 6212 and len({f["group"] for f in pool.values()}) == 4,
          "evaluation groups or GT")
    check(pool.keys().isdisjoint(frames["validation"]) and set(cfg["validation_selection"]) <= frames["validation"].keys(),
          "validation leaked into evaluation")
    return cfg, frames, order, hashes


def edge_excluded(det, origins, side, w, h):
    """Test full containment and distances to *corresponding* interior sides."""
    left, top, right, bottom, score = det[:5]
    if not .15 < score <= .25:
        return False
    for x, y in origins:
        if x <= left and y <= top and right <= x+side and bottom <= y+side:
            if ((x > 0 and left-x <= 4) or (y > 0 and top-y <= 4)
                    or (x+side < w and x+side-right <= 4) or (y+side < h and y+side-bottom <= 4)):
                return True
    return False


def is_supported(method):
    return "_support" in method or method.startswith("pilot04") and method != "pilot04_strict"


def inspect_row(row, source, timed=True):
    """Validate actual batch chunks, quality, plan geometry, and surviving weak boxes."""
    method = row["method"]
    key = row["id"], method, row["batch"], row["repeat"]
    if timed:
        check(math.isfinite(row["ms"]) and row["ms"] > 0, key, "invalid duration")
    core.plan(source, row, method, weak=row["tile"] == 1408)
    n = len(row["origins"])
    b = row["batch"]
    check(type(b) is int and b in (8, 15) and (b == 8 or method in ("grid", "grid_support")), key, "batch limit")
    chunks = [b] * (n // b) + ([n % b] if n % b else [])
    # The old matcher takes its threshold from the method label. Geometry is checked separately.
    hits = core.match(source, row, "pilot04" if is_supported(method) else "grid")
    fields(row, key, id=source["id"], group=source["group"], windows=n, calls=len(chunks), batches=chunks,
           tp=len(hits), fp=len(row["detections"])-len(hits), fn=len(source["boxes"])-len(hits))
    if "_edge" in method:
        check(not any(edge_excluded(d, row["origins"], row["tile"], source["width"], source["height"])
                      for d in row["detections"]), key, "forbidden weak box survived")
    return core.snapshot(row, hits)


def old_records(base, frames, hashes):
    records = {}
    for method in HISTORICAL:
        data = records["pilot04", method, 8] = {}
        for i, source in frames.items():
            for r in REPS:
                name = f"records/evaluation/{i:05}-{method}-b8-r{r}.json"
                contents = (base / name).read_bytes()
                check(hashlib.sha256(contents).hexdigest() == hashes[name], "reference checksum", name)
                row = json.loads(contents)
                fields(row, name, cohort="evaluation", method=method, batch=8, repeat=r)
                data[i, r] = inspect_row(row, source, timed=False)
    for method, tp, fp in (("grid", 5815, 2690), ("pilot04", 5780, 2615)):
        for r in REPS:
            values = [records["pilot04", method, 8][i, r] for i in frames]
            check(sum(len(v.found) for v in values) == tp and sum(v.meta["fp"] for v in values) == fp,
                  "Pilot 04 control", method, r)
    return records


def scheduled_position(modes, mode, j, rep):
    n = len(modes)
    slot = (modes.index(mode) - j - (rep-1)) % n
    return n-1-slot if (j//n + rep-1) % 2 else slot


def series_records(run, series, modes, ids, sources, repeats=REPS):
    order = {i: j for j, i in enumerate(ids)}
    observed = defaultdict(dict)
    for file in sorted((run / "records" / series).glob("*.json")):
        row = load(file)
        m, b, i, r = (row[k] for k in ("method", "batch", "id", "repeat"))
        key = series, m, b
        check(row["series"] == series and i in order and r in repeats and (m, b) in modes
              and (i, r) not in observed[key], file, "unscheduled or duplicate observation")
        timed = series != "thread_validation"
        pos = scheduled_position(modes, (m, b), order[i], r) if timed else modes.index((m, b))
        fields(row, file, position=pos)
        check(file.name == f"{i:05}-{m}-b{b}-r{r}.json", file, "wrong filename")
        try:
            observed[key][i, r] = inspect_row(row, sources[i], timed=timed)
        except Exception as exc:
            raise ValueError(f"{file}: {exc}") from exc
    return observed


def validation_choice(lock, data, ids, modes):
    check(lock["validation_ids"] == ids, "validation lock IDs")
    means = defaultdict(dict)
    for m, b in modes:
        trial = data["validation", m, b]
        check(len(trial) == len(ids)*3, "incomplete validation", m, b)
        means[m][str(b)] = fmean(trial[i, r].meta["ms"] for i in ids for r in REPS)
    for m in MAIN:
        check(means[m].keys() == lock["mean_ms"][m].keys(), "validation batch roster", m)
        fields(lock["mean_ms"][m], m, **means[m])
    chosen = {m: int(min(values, key=lambda b: (values[b], int(b)))) for m, values in means.items()}
    check(lock["selected"] == chosen, "selection.json not determined by validation means", chosen)
    return chosen


def same_plan(left, right):
    return all(left.meta[k] == right.meta[k] for k in ("tile", "origins"))


def edge_test(before, after, source):
    """Predict the full survivor sequence, ignoring GT until the independent rematch."""
    check(same_plan(before, after), source["id"], "edge plan differs")
    drop = np.array([edge_excluded(d, before.meta["origins"], before.meta["tile"],
                                   source["width"], source["height"]) for d in before.coords], dtype=bool)
    # A GT index can legitimately change after removing a higher-scored match.
    exact = np.array_equal(before.coords[~drop, :5], after.coords[:, :5])
    if not exact:
        # Distinguish an invalid deletion from a non-identical control forward pass.
        check(edge_impact(before, after)["not_subsequence"], source["id"], "edge deleted a non-eligible box")
    return dict(frames=1, mismatched=int(not exact), removed=int(drop.sum()),
                removed_tp=int((before.coords[drop, 5] >= 0).sum()),
                removed_fp=int((before.coords[drop, 5] < 0).sum()))


def verify_edge(current, sources):
    report = {}
    for (series, method, batch), data in current.items():
        if "_edge" not in method:
            continue
        base = current.get((series, method.replace("_edge", ""), batch))
        if base is None:
            check(series == "thread", method, "missing edge control")
            continue
        counts = defaultdict(Counter)
        differences = []
        for (i, r), obs in data.items():
            delta = edge_test(base[i, r], obs, sources[i])
            if delta["mismatched"]:
                differences.append([i, r])
            counts[r].update(delta)
        report[f"{series}/{method}"] = dict(repeats=counts, differences=differences)
    return report


def thread_differences(records, series):
    result = []
    for (s, method, b), data in records.items():
        if s == series and method.endswith("_thread"):
            serial = records[s, method.removesuffix("_thread"), b]
            for (i, r), obs in data.items():
                a = serial[i, r]
                if not same_plan(a, obs) or a.signature != obs.signature:
                    result.append([method, i, r])
    return result


def key(row):
    return row["series"], row["method"], int(row["batch"])


def pair_key(row):
    return key(row), (row["base_series"], row["base"], int(row["base_batch"]))


def raw_table(records):
    timings = {}
    for trial, data in records.items():
        for (i, rep), obs in data.items():
            timings[trial, i, rep] = {k: obs.meta[k] for k in (
                "group", "position", "ms", "tp", "fp", "fn", "tile", "batches", "windows", "calls")}
            timings[trial, i, rep]["gt"] = len(obs.found) + obs.meta["fn"]
    return timings


def by_frame(records, repeat=None):
    """Use one quality ledger. Average three durations before pooling frames."""
    result = {}
    for (i, r), obs in records.items():
        if r == (repeat or 1):
            t = obs.meta["ms"] if repeat else fmean(records[i, j].meta["ms"] for j in REPS)
            q = core.rates(len(obs.found), obs.meta["fp"], obs.meta["fn"])
            fields = {k: obs.meta[k] for k in ("group", "tile", "origins", "batches", "windows", "calls")}
            result[i] = dict(q, **fields, mean_ms=t)
    return result


def subsets(sources):
    ids = set(sources)
    parts = {("all", "all"): ids}
    for group in {s["group"] for s in sources.values()}:
        members = {i for i in ids if sources[i]["group"] == group}
        parts["group", group] = members
        parts["leave_one_out", group] = ids - members
    return parts


def double_speed(current, base, ids):
    if base is None:
        return ""
    return sum(base[i]["mean_ms"] >= 2 * current[i]["mean_ms"] for i in ids)


def summary(current, base, ids):
    now = core.aggregate([current[i] for i in ids])
    reference = core.aggregate([base[i] for i in ids]) if base is not None else None
    return dict(now, frames_2x=double_speed(current, base, ids), **core.relative(now, reference))


def verify_metrics(run, current, means, parts, choices, report):
    tables = {k: {} for k in ("summary", "frames", "groups", "repeats", "selected")}
    grid8, grid15 = means[REFERENCE], means.get(("main", "grid", 15))
    ids = parts["all", "all"]
    for k, data in means.items():
        for i, record in data.items():
            tables["frames"][k, i] = record
        for (scope, group), members in parts.items():
            values = summary(data, grid8, members)
            values.update(frames_2x_grid15=double_speed(data, grid15, members))
            if scope == "all":
                tables["summary"][k] = values
            else:
                tables["groups"][k, scope, group] = values
    for r in REPS:
        grid = by_frame(current[REFERENCE], r)
        for k, data in current.items():
            tables["repeats"][k, r] = summary(by_frame(data, r), grid, ids)
    if choices and ("main", "grid", choices["grid"]) in means:
        ref = means["main", "grid", choices["grid"]]
        for m, b in choices.items():
            k = "main", m, b
            if k in means:
                tables["selected"][k] = dict(summary(means[k], ref, ids), grid_batch=choices["grid"])
    keys = dict(summary=key, selected=key, frames=lambda r: (key(r), int(r["id"])),
                groups=lambda r: (key(r), r["scope"], r["group"]),
                repeats=lambda r: (key(r), int(r["repeat"])))
    for name in tables:
        core.check_table(run, name + ".csv", keys[name], tables[name], report)
    report["main_counts"] = {f"{m}/B{b}": [s["tp"], s["fp"], s["fn"]]
                             for (series, m, b), s in tables["summary"].items() if series == "main"}


def pair_roster(keys):
    pairs = set()
    for series, modes in SERIES.items():
        ranked = [(series, m, b) for m, b in modes if (series, m, b) in keys]
        pairs.update((new, old) for old, new in combinations(ranked, 2))
    for base in keys:
        if base[0] == "main" and base[1] in ("grid", "grid_support"):
            pairs.update((now, base) for now in keys if base != now)
    return pairs


def verify_pairs(run, current, means, parts, report):
    frames, changes, paired = {}, {}, {}
    for pair in sorted(pair_roster(current)):
        trial, base = pair
        before, after = means[base], means[trial]
        for i, row in after.items():
            left, right = current[base][i, 1], current[trial][i, 1]
            frames[pair, i] = dict(group=row["group"], delta_ms=row["mean_ms"]-before[i]["mean_ms"],
                                   **core.compare_pair(left, right))
            for j in right.found ^ left.found:
                changes[pair, i, j] = dict(group=row["group"], change="gained" if j in right.found else "lost")
        for (scope, group), ids in parts.items():
            a = core.aggregate([before[i] for i in ids])
            b = core.aggregate([after[i] for i in ids])
            both, neither = 0, 0
            counts = Counter()
            for i in ids:
                left, right = current[base][i, 1].found, current[trial][i, 1].found
                both += len(left & right)
                neither += before[i]["gt"] - len(left | right)
                counts.update({k: v for k, v in frames[pair, i].items() if k not in ("group", "delta_ms")})
            paired[pair, scope, group] = dict(frames=len(ids), gt=b["gt"], both=both, neither=neither,
                delta_ms=b["mean_ms"]-a["mean_ms"], frames_2x=double_speed(after, before, ids),
                **core.relative(b, a), **counts)
    core.check_table(run, "paired.csv", lambda r: (pair_key(r), r["scope"], r["group"]), paired, report)
    core.check_table(run, "paired_frames.csv", lambda r: (pair_key(r), int(r["id"])), frames, report)
    core.check_table(run, "transitions.csv", lambda r: (pair_key(r), int(r["id"]), int(r["gt_index"])),
                     changes, report)


def consistency_pairs(keys):
    for trial in keys:
        series, method, batch = trial
        for r in REPS:
            if r != 1:
                yield trial, trial, r, 1, "repeat"
            same8 = (series, method, 8)
            if batch != 8 and same8 in keys:
                yield trial, same8, r, r, "batch"
            for name in list(SERIES)[:list(SERIES).index(series)]:
                control = (name, method, batch)
                if control in keys:
                    yield trial, control, r, r, "control"
            serial = series, method.removesuffix("_thread"), batch
            if serial != trial and serial in keys:
                yield trial, serial, r, r, "thread"
            if method in HISTORICAL and batch == 8:
                yield trial, ("pilot04", method, batch), r, r, "pilot04"


def verify_consistency(run, current, old, ids, report):
    records = {**old, **current}
    totals, changes = {}, {}
    different = defaultdict(Counter)
    for trial, base, rep, previous, kind in consistency_pairs(current):
        numbers = Counter()
        index = (trial, base), rep, previous, kind
        for i in ids:
            a = records[base][i, previous]
            b = current[trial][i, rep]
            delta = core.compare_pair(a, b)
            numbers.update(delta)
            if delta["plan_changed"] or delta["output_changed"]:
                changes[index, i] = dict(group=b.meta["group"], gained_ids=sorted(b.found-a.found),
                                         lost_ids=sorted(a.found-b.found), **delta)
        totals[index] = dict(frames=len(ids), **numbers)
        different[kind].update(frames=len(ids), **numbers)
    def tag(r):
        return pair_key(r), int(r["repeat"]), int(r["base_repeat"]), r["check"]
    core.check_table(run, "consistency.csv", tag, totals, report)
    core.check_table(run, "consistency_changes.csv", lambda r: (tag(r), int(r["id"])), changes, report)
    report["consistency"] = dict(different)


def edge_impact(old, new):
    # NMS ensures distinct box coordinates. Match survivors without GT, then compare assignments.
    index = {tuple(d[:5]): j for j, d in enumerate(old.coords)}
    kept = [index.get(tuple(d[:5]), -1) for d in new.coords]
    if -1 in kept or kept != sorted(set(kept)):
        return dict(removed=0, removed_tp=0, removed_fp=0, nonweak_removed=0,
                    rematched=0, fp_to_tp=0, tp_to_fp=0, not_subsequence=1)
    gone = np.delete(old.coords, kept, axis=0)
    before, after = old.coords[kept, 5], new.coords[:, 5]
    return dict(removed=len(gone), removed_tp=int((gone[:, 5] >= 0).sum()),
                removed_fp=int((gone[:, 5] == -1).sum()),
                nonweak_removed=int(((gone[:, 4] <= .15) | (gone[:, 4] > .25)).sum()),
                rematched=int((before != after).sum()), fp_to_tp=int(((before < 0) & (after >= 0)).sum()),
                tp_to_fp=int(((before >= 0) & (after < 0)).sum()), not_subsequence=0)


def verify_impact(run, current, parts, report):
    expected = {}
    for trial, data in current.items():
        s, m, b = trial
        if s == "edge" and m.endswith("_edge"):
            base = s, m.removesuffix("_edge"), b
            counts = {k: edge_impact(current[base][k], obs) for k, obs in data.items()}
            for (scope, group), members in parts.items():
                for rep in REPS:
                    total = Counter()
                    for i in members:
                        total.update(counts[i, rep])
                    expected[(trial, base), rep, scope, group] = dict(frames=len(members), **total)
    core.check_table(run, "edge_impact.csv",
                     lambda r: (pair_key(r), int(r["repeat"]), r["scope"], r["group"]), expected, report)


def verify_records(run, cfg, frames, order, old, report):
    ids, valid = order["evaluation"], cfg["validation_selection"]
    api = load(run / "api.json")
    unavailable = set(map(int, api["skipped"]))
    check(unavailable <= {15}, "required B=8 unavailable")
    batches = [p["batch"] for p in api["probes"]]
    check(sorted(batches + list(unavailable)) == [8, 15], "API probes", batches)
    for probe in api["probes"]:
        chunks = [15] if probe["batch"] == 15 else [8, 7]
        fields(probe, "validation API", id=cfg["warmup"][0], grid_calls=chunks,
               grid_tensor_shapes=[[n, 3, 512, 512] for n in chunks], reverse_order=True)
    report["api_probe_batches"] = batches
    report["skipped"] = load(run / "status.json").get("skipped", {})
    def live_modes(series):
        # A B15 failure before warmup compresses the schedule. Mid-series failures leave it intact.
        if series not in ("main", "validation"):
            return SERIES[series]
        attempted = any((run / "records" / series).glob("*-b15-r*.json"))
        if 15 in unavailable or ("15" in report["skipped"] and not attempted):
            return [(m, b) for m, b in SERIES["main"] if b == 8]
        return SERIES["main"]
    val = series_records(run, "validation", live_modes("validation"), valid, frames["validation"])
    lock = load(run / "selection.json")
    candidates = live_modes("validation")
    if "15" in report["skipped"] and "15" not in lock["mean_ms"]["grid"]:
        check(not all(len(val.get(("validation", m, 15), {})) == 3*len(valid) for m in MAIN[:2]),
              "complete validation B15 results cannot be ignored")
        candidates = [(m, b) for m, b in candidates if b == 8]
    chosen = validation_choice(lock, val, valid, candidates)
    report["validation"] = dict(choices=chosen, frames=len(valid), records=sum(map(len, val.values())))
    data = {}
    for s in SERIES:
        data.update(series_records(run, s, live_modes(s), ids, frames["evaluation"]))
    full = {k: d for k, d in data.items() if len(d) == len(ids)*3}
    missing = {}
    for series, modes in SERIES.items():
        for m, b in modes:
            k = series, m, b
            if k not in full:
                found = data.get(k, {})
                gaps = {r: sorted(i for i in ids if (i, r) not in found) for r in REPS}
                missing[k] = dict(records=len(found), expected=len(ids)*3, missing=json.dumps(gaps, separators=(",", ":")))
                check(series == "thread" or b == 15 and (15 in unavailable or "15" in report["skipped"]),
                      k, "missing measurements", len(found))
    # Every adaptive branch uses the same Pilot 04 plan, including strict controls.
    for (s, m, b), block in data.items():
        if m.startswith("pilot04"):
            for (i, r), obs in block.items():
                check(same_plan(obs, old["pilot04", "pilot04", 8][i, r]), s, m, i, r, "adaptive plan changed")
    for i in valid:
        adaptive = val["validation", "pilot04", 8][i, 1]
        for m in ("pilot04", "pilot04_strict"):
            check(all(same_plan(adaptive, val["validation", m, 8][i, r]) for r in REPS),
                  "validation plan mismatch", i, m)
    report.update(records=sum(map(len, data.values())), complete_modes=len(full),
                  partial=["/".join(map(str, k)) for k in sorted(missing)])
    return data, full, val, missing


def optional_thread(run, cfg, frames, current):
    ids = cfg["validation_selection"]
    check_path = run / "thread_check.json"
    evaluated = {k: data for k, data in current.items() if k[0] == "thread"}
    if not check_path.exists():
        check(not evaluated, "measured thread without validation")
        return {"eligible": False, "reason": "thread check unavailable"}
    result = load(check_path)
    check(result["ids"] == ids, "thread validation roster")
    block = series_records(run, "thread_validation", SERIES["thread"], ids, frames["validation"], repeats=(1,))
    count = sum(map(len, block.values()))
    complete = count == len(ids)*len(SERIES["thread"])
    validation = thread_differences(block, "thread_validation") if complete else []
    expected = sorted((m.removesuffix("_thread"), i) for m, i, r in validation)
    check(sorted((d["method"], d["id"]) for d in result["mismatches"]) == expected,
          "thread validation discrepancy list")
    if result["ok"]:
        check(complete and not validation, "thread validation", validation)
    else:
        check(not evaluated and (validation or result.get("error")), "thread validation status")
    full = len(evaluated) == len(SERIES["thread"])
    measured = thread_differences(evaluated, "thread") if full else []
    if full:
        live = load(run / "thread_evaluation.json")
        fields(live, "thread evaluation", ok=not measured, frames=175, repeats=3)
        check(sorted((d["method"], d["id"], d["repeat"]) for d in live["mismatches"]) ==
              sorted((m.removesuffix("_thread"), i, r) for m, i, r in measured),
              "thread evaluation discrepancy list")
    return dict(validation_records=count, validation_ok=result["ok"], validation_mismatch=validation,
                measured_complete=full, measured_mismatch=measured, eligible=bool(result["ok"] and full and not measured))


def verify_run(run, inputs_only=False, records_only=False):
    run = Path(run).resolve()
    base = Path(os.environ.get("BASE", run.parents[1] / "pilot04/20261212T234025Z-m4"))
    cfg, frames, order, hashes = registered_inputs(run)
    evaluation = frames["evaluation"]
    parts = subsets(evaluation)
    report = dict(verified="inputs", evaluation=len(evaluation), gt=sum(len(r["boxes"]) for r in evaluation.values()),
                  groups=Counter(f["group"] for f in evaluation.values()))
    if inputs_only:
        return report
    old = old_records(base, evaluation, hashes)
    data, full, val, missing = verify_records(run, cfg, frames, order, old, report)
    report["verified"] = "records"
    report["edge"] = verify_edge(full, evaluation)
    report["edge_exact"] = all(not v["differences"] for v in report["edge"].values())
    report["thread"] = optional_thread(run, cfg, frames, full)
    if not records_only:
        report["csv_rows"] = {}
        def raw_key(r):
            return key(r), int(r["id"]), int(r["repeat"])
        core.check_table(run, "partial.csv", key, missing, report)
        core.check_table(run, "timings.csv", raw_key, raw_table(data), report)
        core.check_table(run, "validation_timings.csv", raw_key, raw_table(val), report)
        means = {k: by_frame(d) for k, d in full.items()}
        verify_metrics(run, full, means, parts, report["validation"]["choices"], report)
        verify_pairs(run, full, means, parts, report)
        verify_consistency(run, full, old, evaluation, report)
        verify_impact(run, full, parts, report)
        report["verified"] = "records and CSV"
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    scope = p.add_mutually_exclusive_group()
    scope.add_argument("--inputs-only", action="store_true")
    scope.add_argument("--records-only", action="store_true")
    print(json.dumps(verify_run(**vars(p.parse_args())), indent=2, allow_nan=False, ensure_ascii=False))
