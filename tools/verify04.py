"""Recompute Pilot 04 directly from saved final detections, frame annotations and timings.

Standalone, CPU only. No imports from vv and no dependency on its matching, aggregation
or reporting helpers. Supply --inputs-only for a preflight or --records-only before
the CSV export. A normal invocation requires every scheduled measurement and table.
"""
import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import statistics

import numpy as np


FULL = ("grid", "fixed", "six", "pilot02", "pilot04")
CONTROLS = ("pilot02_strict", "pilot04_strict", "grid_support", "six_support")
TRIALS = {("evaluation", m, b) for m in FULL for b in (1, 8)}
TRIALS.update(("evaluation", m, 1) for m in CONTROLS)
TRIALS.update(("pilot01", m, b) for m in ("grid", "pilot02") for b in (1, 2, 4, 8, 15))
SUPPORTED = {"pilot02", "pilot04", "grid_support", "six_support"}
REPS = (1, 2, 3)


def check(test, *context):
    if not test:
        raise ValueError(" | ".join(map(str, context)))


def load(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        table = csv.DictReader(stream)
        check(table.fieldnames and len(set(table.fieldnames)) == len(table.fieldnames), path, "header")
        for line, row in enumerate(table, 2):
            check(None not in row and None not in row.values(), path, line, "ragged CSV")
            yield row


def verify_fields(row, context, **fields):
    for k, expected in fields.items():
        value = row[k]
        if isinstance(expected, float):
            same = math.isclose(float(value), expected, rel_tol=1e-10, abs_tol=1e-10)
        elif isinstance(expected, list):
            same = (json.loads(value) if isinstance(value, str) else value) == expected
        else:
            same = str(value) == str(expected)
        check(same, context, k, "expected", expected, "found", value)


def fixed_plan(w, h, tile):
    # Anchor the last tile against the far edge. Check every strip for gaps.
    stride, count = {1024: (832, 15), 1280: (1040, 8),
                     1408: (1216, 6), 1536: (1152, 6)}[tile]

    def axis(size):
        coords = [0]
        while coords[-1] + tile < size:
            coords.append(min(size - tile, coords[-1] + stride))
        check(coords[-1] + tile == size and all(0 < b-a <= tile for a, b in zip(coords, coords[1:])),
              "coverage gap", tile, size, coords)
        return coords

    xs, ys = axis(w), axis(h)
    check(len(xs) * len(ys) == count, tile, "fixed window count")
    return [[x, y] for y in ys for x in xs]


def plan(source, result, method, weak, ref=None):
    tile, origins = result["tile"], result["origins"]
    base = method.split("_")[0]
    expected = {"grid": 1024, "fixed": 1280, "six": 1408,
                "pilot02": 1536 if weak else 1088, "pilot04": 1408 if weak else 1088}[base]
    w, h = source["width"], source["height"]
    key = source["id"], method
    check(tile == expected, key, "wrong tile", tile, expected)
    if tile != 1088:
        check(origins == fixed_plan(w, h, tile), key, "fixed plan", origins)
    else:
        check(4 <= len(origins) <= 8 and len(set(map(tuple, origins))) == len(origins), key, "adaptive plan")
        for x, y in origins:
            for a, size in ((x, w), (y, h)):
                check(0 <= a <= size-tile and (a % 32 == 0 or a == size-tile), key, "origin", x, y)
        if ref is not None:
            check(origins == ref["results"]["pilot02"]["origins"], key, "frozen25 plan changed")


def iou(a, b):
    # a and b are N x 4 and M x 4 matrices in xyxy coordinates.
    left, top, right, bottom = a.T[:, :, None]
    x, y, x2, y2 = b.T
    width = np.minimum(right, x2) - np.maximum(left, x)
    height = np.minimum(bottom, y2) - np.maximum(top, y)
    common = width.clip(min=0) * height.clip(min=0)
    return common / ((right-left)*(bottom-top) + (x2-x)*(y2-y) - common)


def match(source, result, method):
    """Check order, bounds, remaining duplicates and every claimed GT index."""
    key = source["id"], method
    gt = np.array(source["boxes"], float).reshape(-1, 4)
    check(np.isfinite(gt).all() and (gt[:, 2:] > 0).all(), key, "invalid GT")
    gt[:, 2:] += gt[:, :2]
    predictions = result["detections"]
    check(all(len(d) == 6 and type(d[5]) is int for d in predictions), key, "detection schema")
    matrix = np.asarray(predictions, float).reshape(-1, 6)
    boxes, scores = matrix[:, :4], matrix[:, 4]
    check(np.isfinite(matrix).all() and (boxes[:, :2] >= 0).all()
          and (boxes[:, :2] < boxes[:, 2:]).all()
          and (boxes[:, 2:] <= [source["width"], source["height"]]).all(), key, "invalid box")
    floor = float(np.float32(.15)) if method in SUPPORTED else .25
    check((scores > floor).all() and (scores <= 1).all()
          and (np.diff(scores) <= 0).all(), key, "scores/order")
    check(not (np.triu(iou(boxes, boxes), k=1) > .5).any(), key, "post-NMS duplicate")
    overlap = iou(boxes, gt)
    hits = set()
    for pos, overlaps in enumerate(overlap):
        j = int(overlaps.argmax()) if len(gt) else -1
        if j >= 0 and overlaps[j] >= .5:
            hits.add(j)
            overlap[:, j] = -1
        else:
            j = -1
        check(j == predictions[pos][5], key, pos, "GT match", j, predictions[pos][5])
    return frozenset(hits)


def inputs(run):
    data = load(run / "inputs/frames.json")
    frames = {c: {f["id"]: f for f in data[c]} for c in ("evaluation", "validation", "pilot01")}
    for cohort, n in (("evaluation", 175), ("validation", 126), ("pilot01", 26)):
        check(len(data[cohort]) == len(frames[cohort]) == n, cohort, "duplicate/missing input")
        for i, f in frames[cohort].items():
            check(f["file_name"] == f"{i:05}.jpg" and sorted([f["width"], f["height"]]) == [2160, 3840],
                  cohort, i, "source")
    check(len(set().union(*frames.values())) == 175 + 126 + 26, "cohort overlap")
    proof = load(run / "inputs/pilot01-proof.json")
    valid, buffer = (proof[f"m4-pilot01-{split}-1024"] for split in ("adaptive", "buffer"))
    check(len(valid) == 8 and len(buffer) == 18 and
          set(valid + buffer) == set(proof["songdo02-pilot"]) == frames["pilot01"].keys()
          and not frames["pilot01"].keys() & set(proof["excluded_selector_ids"]), "Pilot 01 IDs")
    cfg = load(run / "config.json")
    verify_fields(cfg, "configuration", seed=42, repeats=3, resolution=512, threshold=.25, floor=.15,
                  gate=.05, gate_size=3, iou=.5, nms_iou=.5, quality_repeat=1)
    order = load(run / "inputs/order.json")
    for cohort, sources in frames.items():
        check(order[cohort] == np.random.default_rng(42).permutation(list(sources)).tolist(),
              cohort, "seed 42 order")
    check(cfg["warmup"] + cfg["validation_selection"] + cfg["validation_profile"] == order["validation"][:20],
          "validation roster")
    modes = [(c, m, b) for c in ("evaluation", "pilot01") for m, b in cfg[c]]
    check(len(modes) == len(TRIALS) and set(modes) == TRIALS, "registered modes")
    evaluation = frames["evaluation"]
    groups = {r["group"] for r in evaluation.values()}
    check(len(groups) == 4 and groups.isdisjoint(r["group"] for r in frames["validation"].values()),
          "group leakage")
    check(sum(len(f["boxes"]) for f in evaluation.values()) == 6212, "GT total")
    for w, h in ((3840, 2160), (2160, 3840)):
        fixed_plan(w, h, 1408)
    frozen = load(run / "inputs/frozen25.json")
    ref = {r["id"]: r for r in frozen["frames"]}
    check(frozen["control"] == "frozen25" and len(frozen["frames"]) == len(ref)
          and ref.keys() == evaluation.keys(), "frozen25 roster")
    old_misses = {}
    for r in rows(run / "inputs/frozen25-misses.csv"):
        key = i, m, j = int(r["id"]), r["method"], int(r["gt_index"])
        check(key not in old_misses and float(r["threshold"]) == .25, "frozen25 ledger", key)
        check([float(r[k]) for k in "xywh"] == evaluation[i]["boxes"][j], key, "GT box")
        old_misses[key] = r["reason"], r["detail"]
    counts = Counter()
    grid_only, adaptive_only = {}, set()
    weak_ids = set()
    for i, frame in ref.items():
        check(all(frame[k] == evaluation[i][k] for k in ("file_name", "width", "height", "boxes", "group")),
              i, "frozen25 source")
        weak = frame["results"]["pilot02"]["tile"] == 1536
        hits = {}
        for m in ("grid", "pilot02"):
            result = frame["results"][m]
            plan(frame, result, m, weak)
            hits[m] = match(frame, result, m)
            counts[m, "tp"] += len(hits[m])
            counts[m, "fp"] += len(result["detections"]) - len(hits[m])
            misses = set(range(len(frame["boxes"]))) - hits[m]
            check(misses == set(map(int, result["misses"])), i, m, "misses")
            for j in misses:
                check(old_misses[i, m, j][0] == result["misses"][str(j)], i, m, j, "frozen25 reason")
        if weak:
            weak_ids.add(i)
            grid_only.update({(i, j): old_misses[i, "pilot02", j] for j in hits["grid"] - hits["pilot02"]})
            adaptive_only.update((i, j) for j in hits["pilot02"] - hits["grid"])
    check(len(old_misses) == 397 + 449, "unexpected frozen25 misses")
    for m, tp, fp in (("grid", 5815, 2690), ("pilot02", 5763, 2665)):
        check((counts[m, "tp"], counts[m, "fp"]) == (tp, fp), "reference counts", m, counts)
        verify_fields(frozen["methods"][m]["evaluation"], m, tp=tp, fp=fp, fn=6212-tp)
    causes = Counter(a for a, b in grid_only.values())
    details = Counter(b for a, b in grid_only.values() if a == "filter")
    check((len(weak_ids), len(grid_only), len(adaptive_only)) == (65, 89, 32)
          and causes == {"threshold": 50, "filter": 33, "detector": 6}, "reference subset", causes)
    report = dict(sources={k: len(v) for k, v in frames.items()}, gt=6212,
                  groups=Counter(f["group"] for f in evaluation.values()), weak=len(weak_ids),
                  frozen25_grid_only=len(grid_only), frozen25_pilot02_only=len(adaptive_only),
                  reasons=causes, filter_details=details)
    return frames, ref, weak_ids, grid_only, report


@dataclass
class Observation:
    meta: dict
    found: frozenset
    signature: bytes
    fp_signature: bytes
    coords: np.ndarray


def observation(source, row, reference):
    """Derive TP, FP and FN from coordinates before using the compact row downstream."""
    m, batch = row["method"], row["batch"]
    check(math.isfinite(row["ms"]) and row["ms"] > 0, "ms must be positive")
    check(type(row["position"]) is int and row["position"] >= 0, "invalid position")
    check(row["group"] == source["group"] and row["branch"] in ("weak", "strong"), "group or branch")
    plan(source, row, m, row["branch"] == "weak", reference)
    count = len(row["origins"])
    full, tail = divmod(count, batch)
    chunks = [batch] * full + ([tail] if tail else [])
    detections = row["detections"]
    found = match(source, row, m)
    truth = len(source["boxes"])
    verify_fields(row, "raw", windows=count, calls=len(chunks), batches=chunks,
                  tp=len(found), fp=len(detections)-len(found), fn=truth-len(found))
    return snapshot(row, found)


def snapshot(row, found):
    a = np.asarray(row["detections"], dtype="<f8").reshape(-1, 6)
    signature = hashlib.sha256(a.tobytes()).digest()
    fp_signature = hashlib.sha256(a[a[:, 5] < 0].tobytes()).digest()
    return Observation({k: v for k, v in row.items() if k != "detections"}, found, signature, fp_signature, a)


def compare_rows(left, right):
    counts = Counter()
    for a, b in zip(left, right, strict=True):
        counts["frames"] += 1
        counts["detections_changed"] += a.signature != b.signature
        counts["gt_sets_changed"] += a.found != b.found
        counts["gained"] += len(b.found - a.found)
        counts["lost"] += len(a.found - b.found)
        counts["fp_boxes_changed"] += a.fp_signature != b.fp_signature
        counts["fp_count_changed"] += a.meta["fp"] != b.meta["fp"]
        counts["delta_fp"] += b.meta["fp"] - a.meta["fp"]
    return dict(counts)


def check_replica(run, ref, report, partial):
    stats = {m: Counter() for m in ("grid", "pilot02")}
    differences = []
    remaining = set((run / "replica").glob("*.json"))
    for i, source in ref.items():
        for m, result in stats.items():
            path = run / "replica" / f"{i:05}-{m}.json"
            if partial and path not in remaining:
                continue
            check(path in remaining, path, "missing replica")
            remaining.remove(path)
            row = load(path)
            hits = match(source, row, m)
            tp, fp, fn = len(hits), len(row["detections"])-len(hits), len(source["boxes"])-len(hits)
            n = len(row["origins"])
            verify_fields(row, path, id=i, group=source["group"], windows=n, calls=n, batches=[1]*n,
                          tp=tp, fp=fp, fn=fn)
            old = source["results"][m]
            a, b = [np.asarray(d["detections"], float).reshape(-1, 6) for d in (old, row)]
            flags = dict(identical=np.array_equal(a, b),
                         same_matching=np.array_equal(a[:, 5], b[:, 5]),
                         same_plans=all(old[k] == row[k] for k in ("origins", "tile")),
                         close=a.shape == b.shape and bool((abs(a[:, :5]-b[:, :5]) <= .0001).all()))
            if not all(flags.values()):
                differences.append(dict(id=i, method=m, **flags))
            result.update(frames=1, tp=tp, fp=fp, fn=fn, **{k: int(v) for k, v in flags.items()})
    check(not remaining, "extra replica files", remaining)
    path = run / "replication.json"
    if path.exists() or not partial:
        record = load(path)
        key = lambda x: (x["id"], x["method"])
        check(record["stats"] == stats and record["exact"] == (not differences) and
              sorted(record["discrepancies"], key=key) == sorted(differences, key=key), "replication.json")
    report["untimed_replication"] = dict(stats=stats, discrepancies=len(differences),
        complete=all(row["frames"] == len(ref) for row in stats.values()))


def check_validation(run, frames, report, partial):
    cfg = load(run / "config.json")
    path = run / "api.json"
    skipped = set()
    if path.exists() or not partial:
        api = load(path)
        skipped = set(map(int, api["skipped"]))
        batches = [item["batch"] for item in api["probes"]]
        check(sorted(batches + list(skipped)) == [1, 2, 4, 8, 15], path, "batch probes")
        for item in api["probes"]:
            b = item["batch"]
            chunks = [min(15-j, b) for j in range(0, 15, b)]
            verify_fields(item, path, id=cfg["warmup"][0], grid_calls=chunks, reverse_order=True,
                          grid_tensor_shapes=[[n, 3, 512, 512] for n in chunks])
            if b == 1:
                verify_fields(item, path, grid_equals_original=True, pilot02_equals_original=True)
        report["api_probe_batches"] = batches
        report["api_skipped"] = api["skipped"]
    path = run / "selection.json"
    if partial and not path.exists():
        return skipped
    lock = load(path)
    ids = cfg["validation_selection"]
    check(lock["validation_ids"] == ids, path, "validation IDs")
    possible = {(m, b, i, r) for m in FULL for b in (1, 8) for i in ids for r in REPS}
    values = defaultdict(list)
    for file in sorted((run / "validation").glob("*.json")):
        row = load(file)
        key = m, b, i, r = tuple(row[k] for k in ("method", "batch", "id", "repeat"))
        check(key in possible and row["cohort"] == "validation", file, "validation mode")
        possible.remove(key)
        row["branch"] = "weak" if row["tile"] in (1408, 1536) else "strong"
        observation(frames["validation"][i], row, None)
        values[m, b].append(row["ms"])
    chosen = {}
    for m in FULL:
        means = {str(b): statistics.fmean(values[m, b]) for b in (1, 8) if values[m, b]}
        verify_fields(lock["mean_ms"][m], m, **means)
        if not possible:
            chosen[m] = 1 if means["1"] <= means["8"] else 8
    check(lock["selected"] == chosen and (not possible or partial), path, "selection", chosen)
    report["validation_selected"] = chosen
    return skipped


def read_measurements(run, frames, ref, weak_ids, report, allow_partial, skipped):
    observations = defaultdict(dict)
    branches = {}
    plans = {}
    replica = defaultdict(Counter)
    config, order = load(run / "config.json"), load(run / "inputs/order.json")
    for cohort in ("evaluation", "pilot01"):
        modes = [tuple(x) for x in config[cohort] if x[1] not in skipped]
        n = len(modes)
        sequence = {i: j for j, i in enumerate(order[cohort])}
        for path in sorted((run / "records" / cohort).glob("*.json")):
            row = load(path)
            m, b, i, r = (row[k] for k in ("method", "batch", "id", "repeat"))
            mode = (cohort, m, b)
            check(row["cohort"] == cohort and mode in TRIALS and i in frames[cohort]
                  and r in REPS and (i, r) not in observations[mode], path, "unexpected or duplicate record")
            j, rep = sequence[i], r-1
            slot = (modes.index((m, b)) - j - rep) % n
            expected = n - 1 - slot if (j // n + rep) % 2 else slot
            check(row["position"] == expected, path, "scheduled position", expected)
            if cohort == "evaluation":
                check((row["branch"] == "weak") == (i in weak_ids), path, "branch changed")
            check(branches.setdefault((cohort, i), row["branch"]) == row["branch"], path, "unstable branch")
            key = cohort, i, (m.split("_")[0] if row["branch"] == "weak" else "adaptive")
            if m.startswith("pilot"):
                check(plans.setdefault(key, row["origins"]) == row["origins"], path, "plan changed")
            try:
                obs = observation(frames[cohort][i], row, ref.get(i) if cohort == "evaluation" else None)
            except Exception as e:
                raise ValueError(f"{path}: {e}") from e
            observations[mode][i, r] = obs
            if cohort == "evaluation" and b == 1 and m in ("grid", "pilot02"):
                old = ref[i]["results"][m]["detections"]
                new = row["detections"]
                old_hits = {d[5] for d in old if d[5] >= 0}
                stats = replica[f"{m}_r{r}"]
                stats["frames"] += 1
                stats["exact"] += old == new
                stats["within_1e-4"] += int(len(old) == len(new) and np.allclose(old, new, rtol=0, atol=1e-4))
                stats["tp"] += len(obs.found)
                stats["fp"] += obs.meta["fp"]
                stats["gained"] += len(obs.found - old_hits)
                stats["lost"] += len(old_hits - obs.found)
    complete = {mode for mode, data in observations.items() if len(data) == 3 * len(frames[mode[0]])}
    missing = {"/".join(map(str, mode)): len(frames[mode[0]]) * 3 - len(observations.get(mode, ()))
               for mode in sorted(TRIALS - complete)}
    check(allow_partial or not missing, "missing records", missing)
    report.update(records=sum(map(len, observations.values())), complete_modes=len(complete),
                  missing_records=missing, timed_replication=dict(replica))
    changed = {}
    batch_diff = {}
    on_strong = {}
    for mode in sorted(complete):
        c, m, b = mode
        key = f"{c}/{m}/B{b}"
        x = observations[mode]
        ids = sorted(frames[c])
        for r in (2, 3):
            delta = compare_rows((x[i, 1] for i in ids), (x[i, r] for i in ids))
            if delta["detections_changed"]:
                changed[f"{key}/r{r}"] = delta
        if b != 1 and (c, m, 1) in complete:
            base = observations[c, m, 1]
            batch_diff[key] = compare_rows((base[i, 1] for i in ids), (x[i, 1] for i in ids))
        if m.startswith("pilot04") and (c, m.replace("04", "02"), b) in complete:
            base = observations[c, m.replace("04", "02"), b]
            index = [(i, r) for i in ids if i not in weak_ids for r in REPS]
            on_strong[key] = compare_rows((base[k] for k in index), (x[k] for k in index))
    report.update(different_repeats=changed, batch_vs_B1_repeat1=batch_diff, strong_vs_pilot02_all_repeats=on_strong)
    return observations, complete


def rates(tp, fp, fn):
    return dict(tp=tp, fp=fp, fn=fn, gt=tp+fn,
                precision=tp/max(1, tp+fp), recall=tp/max(1, tp+fn))


def frame_stats(data, i, repeat=None):
    main = data[i, repeat or 1].meta
    ms = statistics.fmean(data[i, r].meta["ms"] for r in REPS) if repeat is None else main["ms"]
    return dict(**rates(main["tp"], main["fp"], main["fn"]), mean_ms=ms,
                **{k: main[k] for k in ("group", "branch", "windows", "calls", "batches", "tile", "origins")})


def aggregate(values):
    times = sorted(r["mean_ms"] for r in values)
    n = len(times)
    check(n, "empty aggregation")
    t = statistics.fmean(times)
    x = .95 * (n - 1)
    lo = int(x)
    p95 = times[lo] + (x-lo) * (times[math.ceil(x)] - times[lo])
    totals = {k: sum(row[k] for row in values) for k in ("tp", "fp", "fn", "windows", "calls")}
    return dict(frames=n, **rates(totals["tp"], totals["fp"], totals["fn"]),
                total_windows=totals["windows"], total_calls=totals["calls"],
                windows=totals["windows"]/n, calls=totals["calls"]/n, mean_ms=t,
                median_ms=float(statistics.median(times)), p95_ms=float(p95), fps=1000/t)


def relative(current, baseline):
    if baseline is None:
        return dict(speedup="", delta_precision_pp="", delta_recall_pp="", meets_goal="")
    ratio = baseline["mean_ms"] / current["mean_ms"]
    dp = 100 * (current["precision"] - baseline["precision"])
    dr = 100 * (current["recall"] - baseline["recall"])
    # Use exact rational differences for inclusive pass/fail boundaries.
    def delta(field):
        def rate(row):
            return Fraction(row["tp"], max(1, row["tp"] + row[field]))
        return 100 * (rate(current) - rate(baseline))
    return dict(speedup=ratio, delta_precision_pp=dp, delta_recall_pp=dr,
                meets_goal=ratio >= 2 and abs(delta("fp")) <= 1 and delta("fn") >= -2)


def table_key(r):
    return r["cohort"], r["method"], int(r["batch"])


def check_table(run, name, key, expected, report):
    seen = set()
    for r in rows(run / name):
        k = key(r)
        check(k not in seen and k in expected, name, k, "unexpected/duplicate")
        seen.add(k)
        verify_fields(r, (name, k), **expected[k])
    missing = expected.keys() - seen
    check(not missing, name, "missing rows", len(missing), next(iter(missing), None))
    report["csv_rows"][name] = len(seen)


def verify_misses(run, frames, observations, report):
    pending = {(mode, i, r, j) for mode, data in observations.items() for (i, r), obs in data.items()
               for j in range(len(frames[mode[0]][i]["boxes"])) if j not in obs.found}
    total = len(pending)
    causes = {}
    audit = load(run / "audit.json")
    unresolved = {((r["cohort"], r["method"], r["batch"]), r["id"], r["repeat"]) for r in audit["errors"]}
    n = sum(map(len, observations.values()))
    verify_fields(audit["totals"], "audit.json", records=n, checked=n, exact=n-len(unresolved))
    report["unresolved_audits"] = len(unresolved)
    for row in rows(run / "misses.csv"):
        key = mode, i, r, j = table_key(row), int(row["id"]), int(row["repeat"]), int(row["gt_index"])
        check(key in pending, "misses.csv unexpected/duplicate", key)
        pending.remove(key)
        if r == 1:
            causes[mode, i, j] = row["reason"], row["detail"]
        source = frames[mode[0]][i]
        meta = observations[mode][i, r].meta
        expected = dict(zip("xywh", map(float, source["boxes"][j])))
        expected.update(group=source["group"], branch=meta["branch"])
        verify_fields(row, key, **expected)
        if (mode, i, r) in unresolved:
            verify_fields(row, key, reason="unresolved", detail="replay_mismatch")
            continue
        # Recover the first failed stage from the saved evidence, when available.
        if {"visible", "best_iou", "best_matching_score", "after_nms", "after_seam", "after_support"} <= row.keys():
            frac = float(row["visible"])
            floor = float(np.float32(.15)) if mode[1] in SUPPORTED else .25
            if frac == 0:
                cause = "outside", "no_intersection"
            elif frac < 1 - 1e-9:
                cause = "cut", "partial"
            elif float(row["best_iou"]) < .5:
                cause = "detector", "no_raw_iou50"
            elif float(row["best_matching_score"]) <= floor:
                cause = "threshold", "below_floor"
            else:
                flags = ("nms", "seam", "support")
                cause = "filter", next((f for f in flags if row["after_"+f] in ("False", "0")), "one_to_one")
            check(cause == (row["reason"], row["detail"]), key, "FN stage", cause, row)
    check(not pending, "missing FN rows", len(pending), next(iter(pending), None))
    report["csv_rows"]["misses.csv"] = total
    return causes


def compare_pair(old, new):
    # Use the same one-to-one convention for comparing spatial FP sets as for GT.
    first, second = old.coords, new.coords
    a = first[first[:, 5] < 0, :4]
    b = second[second[:, 5] < 0, :4]
    common = 0
    if old.fp_signature == new.fp_signature:
        common = len(a)
    elif len(a) and len(b):
        scores = iou(b, a)
        for row in scores:
            best = row.argmax()
            if row[best] >= .5:
                common += 1
                scores[:, best] = -1
    return dict(gained=len(new.found - old.found), lost=len(old.found - new.found),
                delta_tp=len(new.found)-len(old.found), delta_fp=len(b)-len(a),
                fp_added=len(b)-common, fp_removed=len(a)-common,
                plan_changed=int(any(old.meta[k] != new.meta[k] for k in ("origins", "tile"))),
                output_changed=int(old.signature != new.signature),
                outside_atol=int(first.shape != second.shape or (abs(first-second) > .0001).any()),
                assignment_changed=int(not np.array_equal(first[:, 5], second[:, 5])),
                gt_set_changed=int(old.found != new.found), fp_count_changed=int(len(a) != len(b)),
                fp_output_changed=int(old.fp_signature != new.fp_signature))


def verify_pairs(run, observations, means, summary, groups, lost89, causes, report):
    expected, frames, changes = {}, {}, {}
    # Reconstruct the required diagnostic comparisons separately from the report generator.
    baselines = {
        "pilot02": ("fixed", "six", "pilot02_strict", "grid_support", "six_support"),
        "pilot04": ("fixed", "six", "pilot02", "pilot04_strict", "grid_support", "six_support"),
        "pilot02_strict": ("fixed", "six"),
        "pilot04_strict": ("fixed", "six", "pilot02_strict"),
        "six_support": ("six", "grid_support"),
    }
    for mode in summary:
        cohort, method, batch = mode
        if cohort != "evaluation" or method == "grid":
            continue
        for base in ("grid", *baselines.get(method, ())):
            other = cohort, base, batch
            if other not in summary:
                continue
            totals = defaultdict(Counter)
            for i, r in observations[mode]:
                if r != 1:
                    continue
                new = observations[mode][i, r]
                old = observations[other][i, r]
                group = new.meta["group"]
                branch = new.meta["branch"]
                delta = compare_pair(old, new)
                times = means[mode, i]["mean_ms"] - means[other, i]["mean_ms"]
                frames[mode, base, i] = dict(group=group, branch=branch, delta_ms=times, **delta)
                for j in old.found ^ new.found:
                    missed = other if j in new.found else mode
                    reason, detail = causes[missed, i, j]
                    changes[mode, base, i, j] = dict(group=group, branch=branch, frozen89=(i, j) in lost89,
                        change="gained" if missed == other else "lost", miss_method=missed[1],
                        reason=reason, detail=detail)
                delta.update(both=len(old.found & new.found),
                             neither=means[mode, i]["gt"]-len(old.found | new.found))
                for g in ("all", group):
                    for z in ("all", branch):
                        totals[g, z].update(delta)
            for (g, z), tally in totals.items():
                a = groups.get((other, g, z), summary[other])
                b = groups.get((mode, g, z), summary[mode])
                ratios = relative(b, a)
                ratios.pop("meets_goal")
                expected[mode, base, g, z] = dict(frames=b["frames"], gt=b["gt"],
                    delta_ms=b["mean_ms"]-a["mean_ms"], **ratios, **tally)
    check_table(run, "paired.csv", lambda r: (table_key(r), r["base"], r["group"], r["branch"]), expected, report)
    check_table(run, "paired_frames.csv", lambda r: (table_key(r), r["base"], int(r["id"])), frames, report)
    check_table(run, "transitions.csv", lambda r: (table_key(r), r["base"], int(r["id"]), int(r["gt_index"])),
                changes, report)


CAUSES = ("threshold", "detector", "filter", "nms", "seam", "support", "one_to_one")
ALL_CAUSES = (*CAUSES, "outside", "cut")


def count_causes(labels, fields=ALL_CAUSES):
    count = Counter()
    for cause, detail in labels:
        count[cause] += 1
        if cause == "filter":
            count[detail] += 1
    return {k: count[k] for k in fields}


def sections(metadata, empty=False):
    """Frame IDs by original group and original branch, including pooled margins."""
    pools = defaultdict(set)
    for i, (group, branch) in metadata.items():
        for g in ("all", group):
            for b in ("all", branch):
                pools[g, b].add(i)
    if empty:
        for group in {"all"} | {g for g, b in metadata.values()}:
            for branch in ("all", "weak", "strong"):
                pools.setdefault((group, branch), set())
    return pools


def historical_tables(ref, old, current, lost89):
    """Recovery and losses are operations on (frame, GT) sets, not net changes."""
    history, recovery = {}, {}
    labels = {i: (f["group"], "weak" if old["pilot02", i].meta["tile"] == 1536 else "strong")
              for i, f in ref.items()}
    for (group, branch), ids in sections(labels, empty=True).items():
        hits = {m: {(i, j) for i in ids for j in old[m, i].found} for m in ("grid", "pilot02")}
        fp = {m: sum(len(old[m, i].coords) for i in ids) - len(found) for m, found in hits.items()}
        grid, pilot = hits["grid"], hits["pilot02"]
        only = grid - pilot
        reasons = {k: "" for k in ALL_CAUSES}
        if branch == "weak":
            reasons = count_causes(lost89[k] for k in only)
        history[group, branch] = dict(frames=len(ids), gt=sum(len(ref[i]["boxes"]) for i in ids),
            grid_tp=len(grid), grid_fp=fp["grid"], pilot02_tp=len(pilot), pilot02_fp=fp["pilot02"],
            grid_only=len(only), pilot02_only=len(pilot-grid), **reasons)
        if branch != "weak":
            continue
        for mode, data in current.items():
            if mode[0] != "evaluation":
                continue
            now = {(i, j) for i in ids for j in data[i, 1].found}
            recovered = now & only
            recovery[mode, group] = dict(weak_frames=len(ids), original89=len(only), recovered89=len(recovered),
                other_gains_vs_frozen02=len(now - grid - pilot), lost_vs_frozen02=len(pilot - now),
                delta_fp_vs_frozen02=sum(data[i, 1].meta["fp"] for i in ids)-fp["pilot02"],
                **count_causes((lost89[k] for k in recovered), CAUSES))
    return history, recovery


def reason_table(current, lost89, causes):
    """Count eligible GT and intersect with the verified repeat-one FN ledger."""
    expected = {}
    historical = defaultdict(set)
    for i, j in lost89:
        historical[i].add(j)
    for mode, data in current.items():
        cohort, method, batch = mode
        metadata = {i: (o.meta["group"], o.meta["branch"]) for (i, r), o in data.items() if r == 1}
        # Accumulate contributions per frame first. A scope with zero eligible GT still has frames.
        contributions = defaultdict(dict)
        for i in metadata:
            obs = data[i, 1]
            scopes = {"all": range(len(obs.found) + obs.meta["fn"])}
            if cohort == "evaluation":
                scopes["frozen89"] = historical[i]
                pilot = "pilot02_strict" if method.endswith("_strict") else "pilot02"
                for base in ("grid", pilot):
                    key = cohort, base, batch
                    if key != mode and key in current:
                        scopes[base + "_hits"] = current[key][i, 1].found
            for scope, eligible in scopes.items():
                missing = set(eligible) - obs.found
                labels = [causes[mode, i, j] for j in missing]
                counts = count_causes(labels)
                unknown = sum(c not in ("threshold", "detector", "filter", "outside", "cut") for c, d in labels)
                contributions[scope][i] = dict(frames=1, observations=len(eligible),
                                               missed=len(missing), unknown=unknown, **counts)
        for (group, branch), ids in sections(metadata).items():
            for scope, pieces in contributions.items():
                if scope != "frozen89" or branch == "weak":
                    total = Counter()
                    for i in ids:
                        total.update(pieces[i])
                    expected[mode, group, branch, scope] = total
    return expected


def consistency_tables(current, old):
    totals, changes = {}, {}
    for mode, data in current.items():
        cohort, method, batch = mode
        previous = (cohort, method.replace("pilot04", "pilot02"), batch)
        single = (cohort, method, 1)
        for r in REPS:
            pairs = []
            if r != 1:
                pairs.append(("repeat", mode, 1))
            if batch != 1 and single in current:
                pairs.append(("batch", single, r))
            if cohort == "evaluation" and method in ("grid", "pilot02") and batch == 1:
                pairs.append(("frozen25", mode, None))
            if previous != mode and previous in current:
                pairs.append(("strong", previous, r))
            for kind, base, rep in pairs:
                key = (mode, r, kind)
                branch = "strong" if kind == "strong" else "all"
                meta = dict(base=base[1], base_batch=base[2], base_repeat=rep or "", branch=branch)
                counts = Counter()
                for (i, repeat), new in data.items():
                    if repeat != r or branch not in ("all", new.meta["branch"]):
                        continue
                    before = old[method, i] if rep is None else current[base][i, rep]
                    delta = compare_pair(before, new)
                    counts.update(frames=1, **delta)
                    if delta["plan_changed"] or delta["output_changed"]:
                        changes[key, i] = dict(group=new.meta["group"], gained_ids=sorted(new.found-before.found),
                                               lost_ids=sorted(before.found-new.found), **meta, **delta)
                totals[key] = dict(meta, **counts)
    return totals, changes


def verify_diagnostics(run, observations, complete, ref, lost89, causes, report):
    current = {mode: observations[mode] for mode in complete}
    # inputs() already rematched every reference GT index independently.
    old = {(m, i): snapshot(d, frozenset(a[5] for a in d["detections"] if a[5] >= 0))
           for i, f in ref.items() for m, d in f["results"].items()}
    frozen, recovery = historical_tables(ref, old, current, lost89)
    check_table(run, "frozen25.csv", lambda r: (r["group"], r["branch"]), frozen, report)
    check_table(run, "recovery.csv", lambda r: (table_key(r), r["group"]), recovery, report)
    check_table(run, "reasons.csv", lambda r: (table_key(r), r["group"], r["branch"], r["scope"]),
                reason_table(current, lost89, causes), report)
    totals, changes = consistency_tables(current, old)
    def key(r):
        return table_key(r), int(r["repeat"]), r["check"]
    check_table(run, "consistency.csv", key, totals, report)
    check_table(run, "consistency_changes.csv", lambda r: (key(r), int(r["id"])), changes, report)


def verify_tables(run, frames, observations, complete, lost89, report, ref):
    report["csv_rows"] = {}
    causes = verify_misses(run, frames, observations, report)
    timings, means, summary, groups, repeats, recovered = {}, {}, {}, {}, {}, {}
    for mode, data in observations.items():
        for (i, r), obs in data.items():
            timings[mode, i, r] = {k: obs.meta[k] for k in (
                "group", "branch", "ms", "position", "windows", "calls", "batches", "tile", "tp", "fp", "fn")}
            timings[mode, i, r]["gt"] = len(frames[mode[0]][i]["boxes"])
    for mode in complete:
        cohort, method, batch = mode
        data = observations[mode]
        values = {i: frame_stats(data, i) for i in frames[cohort]}
        means.update({(mode, i): v for i, v in values.items()})
        summary[mode] = aggregate(list(values.values()))
        for name, value in (("gt", lambda obs: obs.found),
                            ("fp_count", lambda obs: obs.meta["fp"]),
                            ("output", lambda obs: obs.signature)):
            summary[mode][f"repeat_{name}_changed"] = sum(
                len({value(data[i, r]) for r in REPS}) > 1 for i in values)
        for r in REPS:
            repeats[mode, r] = aggregate([frame_stats(data, i, r) for i in values])
        if cohort == "evaluation":
            for g in {"all"} | {v["group"] for v in values.values()}:
                for branch in ("all", "weak", "strong"):
                    subset = [v for v in values.values() if g in ("all", v["group"])
                              and branch in ("all", v["branch"])]
                    if subset and (g, branch) != ("all", "all"):
                        groups[mode, g, branch] = aggregate(subset)
            for (i, j), (reason, detail) in lost89.items():
                current, sub = causes.get((mode, i, j), ("", ""))
                recovered[mode, i, j] = dict(group=values[i]["group"], reason=reason, detail=detail,
                    found=j in data[i, 1].found, current_reason=current, current_detail=sub)
    for (c, m, b), stats in summary.items():
        stats.update(relative(stats, summary.get((c, "grid", b))))
    for table in (groups, repeats):
        for ((c, m, b), *axes), stats in table.items():
            stats.update(relative(stats, table.get(((c, "grid", b), *axes))))
    check_table(run, "summary.csv", table_key, summary, report)
    choices = report.get("validation_selected", {})
    selected = {}
    if choices and ("evaluation", "grid", choices["grid"]) in summary:
        base = summary["evaluation", "grid", choices["grid"]]
        for m, b in choices.items():
            key = ("evaluation", m, b)
            if key in summary:
                selected[key] = {k: v for k, v in summary[key].items() if not k.startswith("repeat_")}
                selected[key].update(grid_batch=choices["grid"], **relative(summary[key], base))
    check_table(run, "selected.csv", table_key, selected, report)
    check_table(run, "timings.csv", lambda r: (table_key(r), int(r["id"]), int(r["repeat"])), timings, report)
    check_table(run, "frames.csv", lambda r: (table_key(r), int(r["id"])), means, report)
    check_table(run, "repeats.csv", lambda r: (table_key(r), int(r["repeat"])), repeats, report)
    check_table(run, "groups.csv", lambda r: (table_key(r), r["group"], r["branch"]), groups, report)
    check_table(run, "recovery89.csv", lambda r: (table_key(r), int(r["id"]), int(r["gt_index"])), recovered, report)
    report["recovered89_repeat1"] = {f"{m}/B{b}": sum(v["found"] for (k, i, j), v in recovered.items()
                                                       if k == (c, m, b))
                                     for c, m, b in sorted(complete) if c == "evaluation"}
    verify_pairs(run, observations, means, summary, groups, lost89, causes, report)
    verify_diagnostics(run, observations, complete, ref, lost89, causes, report)


def verify_run(run, inputs_only=False, records_only=False, allow_partial=False):
    frames, ref, weak_ids, lost89, report = inputs(run)
    if inputs_only:
        report["verified"] = "inputs"
        return report
    skipped = check_validation(run, frames, report, allow_partial)
    check_replica(run, ref, report, allow_partial)
    observations, complete = read_measurements(run, frames, ref, weak_ids, report, allow_partial, skipped)
    if not records_only:
        verify_tables(run, frames, observations, complete, lost89, report, ref)
    report["verified"] = "records" if records_only else "records and CSV"
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    scope = p.add_mutually_exclusive_group()
    scope.add_argument("--inputs-only", action="store_true")
    scope.add_argument("--records-only", action="store_true")
    p.add_argument("--allow-partial", action="store_true", help="List missing records and check only available modes")
    args = p.parse_args()
    print(json.dumps(verify_run(**vars(args)), indent=2, ensure_ascii=False, allow_nan=False))
