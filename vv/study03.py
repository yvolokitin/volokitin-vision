"""Fix operating points on validation, then evaluate the exact same thresholds elsewhere."""
from collections import Counter
import csv
import json

import numpy as np

from .capture03 import read_npz, plans, assemble, digest
from .manifest03 import save, read
from .metrics03 import REASONS, THRESHOLDS, audit, calibrate, metrics, stages
from .windows03 import LABELS, selector_for, support_rule


def write_csv(path, rows, columns=None):
    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns or rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def frame_analysis(source, run, points=None):
    file = f"{source['id']:05}.npz"
    heats = read_npz(run / "heat" / file)
    candidates = read_npz(run / "candidates" / file)
    size = (source["width"], source["height"])
    processed = {}
    for key, view in plans(size, heats).items():
        side, origins = view
        group = (side, tuple(origins))
        if group not in processed:
            raw = assemble(candidates, side, origins)
            processed[group] = raw, stages(raw, origins, side, *size)
        index = points[key] if points else None
        yield key, audit(key, source, heats, view, *processed[group], index)


def empty():
    return {key: np.zeros((len(THRESHOLDS), 3), dtype=np.int64) for key in LABELS}


def validation(rows, run, config, manifest, frozen=None):
    if not rows or any(row["split"] != "validation" for row in rows):
        raise ValueError("Calibration requires validation frames only")
    counts = empty()
    for source in rows:
        for key, (table, _, _) in frame_analysis(source, run):
            counts[key] += table
    targets = [config["target"], *config["sensitivity_targets"]]
    selected = {}
    for target in targets:
        selected[str(target)] = {k: (100 if k == "pilot02" else calibrate(table, target))
                                 for k, table in counts.items()}
    key = str(config["target"])
    lock = dict(manifest_sha256=digest(manifest), config=config,
                validation_ids=[s["id"] for s in rows], indices=selected,
                thresholds={k: float(THRESHOLDS[i]) for k, i in selected[key].items()})
    if frozen:
        previous = read(frozen)
        if any(previous[k] != lock[k] for k in ("manifest_sha256","config","validation_ids")):
            raise ValueError("Frozen thresholds apply to a different experiment")
        if (set(previous["indices"]) != set(selected) or
                any(set(v) != set(LABELS) or any(type(i) is not int or not 0 <= i < len(THRESHOLDS)
                                                 for i in v.values()) or v["pilot02"] != 100
                    for v in previous["indices"].values())):
            raise ValueError("Invalid frozen indices")
        if previous["thresholds"] != {k: THRESHOLDS[i] for k,i in previous["indices"][key].items()}:
            raise ValueError("Frozen thresholds differ from their registered indices")
        save(run / "local_validation.json", lock)
        lock = previous
    save(run / "thresholds.json", lock)
    return lock, counts


def curve(counts):
    return [[m["recall"], m["precision"]] for m in map(metrics, counts[::-1]) if m["tp"] + m["fp"]]


def score(rows, run, lock, expected):
    """The excluded pool gets a separate audit. Only evaluation enters the headline metrics."""
    config = lock["config"]
    target = str(config["target"])
    points = lock["indices"][target]
    pooled = {split: empty() for split in ("validation","evaluation","excluded")}
    frames, stats, misses = [], [], []
    for n, source in enumerate(rows):
        if n % 50 == 0:
            print(f"Audit {n+1}/{len(rows)}", flush=True)
        split, i = source["split"], source["id"]
        results = {}
        for key, (counts, result, ledger) in frame_analysis(source, run, points):
            pooled[split][key] += counts
            results[key] = result
            prefix = dict(split=split, id=i, group=source["group"], method=key,
                          threshold=THRESHOLDS[points[key]])
            reasons = Counter(result["misses"].values())
            stats.append(dict(**prefix, **metrics(counts[points[key]]),
                              **{f"fn_{k}": reasons[k] for k in REASONS},
                              tile=result["tile"], calls=len(result["origins"]),
                              origins=json.dumps(result["origins"], separators=(",",":"))))
            for record in ledger:
                x, y, w, h = source["boxes"][record["gt_index"]]
                misses.append(dict(**prefix, x=x, y=y, w=w, h=h, **record))
        if split == "evaluation":
            frames.append({**source, "results": results})
    if any(not np.array_equal(expected[k], pooled["validation"][k]) for k in LABELS):
        raise ValueError("Validation counts changed during evaluation")
    write_csv(run / "frames.csv", stats)
    write_csv(run / "misses.csv", misses,
              "split id group method threshold x y w h gt_index reason detail visible best_iou "
              "best_matching_score above_floor after_nms after_seam after_support".split())
    sensitivity, pr, methods = [], [], {}
    for key, label in LABELS.items():
        ratio, gate = support_rule(key)
        method = methods[key] = dict(label=label, threshold=THRESHOLDS[points[key]], frozen=key=="pilot02",
                                     heat=selector_for(key), floor_ratio=ratio, min_heat=gate, pr={})
        for split in ("validation", "evaluation", "excluded"):
            counts = pooled[split][key]
            method[split] = metrics(counts[points[key]])
            if split == "excluded":
                continue
            method["pr"][split] = curve(counts)
            pr.extend(dict(split=split, method=key, threshold=t, **metrics(c))
                      for t, c in zip(THRESHOLDS, counts))
            for calibrated_at, group in lock["indices"].items():
                point = group[key]
                sensitivity.append(dict(target=calibrated_at, split=split, method=key,
                                        threshold=THRESHOLDS[point], **metrics(counts[point])))
    write_csv(run / "precision_recall.csv", pr)
    write_csv(run / "operating_points.csv", sensitivity)
    save(run / "quality.json", dict(methods=methods, frames=frames))
    return methods, frames
