"""Paired sequence bootstrap of Pilot 22 VisDrone AP. See uncertainty22.md."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from . import data17, vismetric17 as metric

SEEDS = (42, 17, 91)
METRICS = ("ap", *metric.CLASSES, "ap50", "ap75")
CONTROLS = ("weighted", "nms", "single", "geometry")
METHODS = ("nms", "weighted", "single", "cross", "geometry")


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def groups(images):
    """Use the first stem token and join sequences sharing an identical JPEG."""
    parent = {}

    def representative(key):
        while parent[key] != key:
            key = parent[key]
        return key

    previous = {}
    for stem in sorted(images):
        key = stem.split("_")[0]
        parent.setdefault(key, key)
        a = representative(key)
        b = representative(previous.setdefault(images[stem], key))
        parent[max(a, b)] = min(a, b)
    return {key: representative(key) for key in sorted(parent)}


def samples(images, train_names, draws, seed):
    """Return original multiplicities, each leave-one-out and paired resamples."""
    if draws < 1:
        raise ValueError("Need positive draw count")
    merge = groups(images)
    group_names = sorted(set(merge.values()))
    by_frame = {s: group_names.index(merge[s.split("_")[0]]) for s in sorted(images)}
    sizes = np.bincount(list(by_frame.values()))
    rng = np.random.Generator(np.random.PCG64(seed))
    parts, subsets = [], {}
    for label, train in (("full", []), (None, sorted(train_names)[:256]),
                         ("exclude_all_training_prefix", train_names)):
        overlap = {merge.get(s.split("_")[0]) for s in train}
        valid = [i for i, g in enumerate(group_names) if g not in overlap]
        k = len(valid)
        if k < 2:
            raise ValueError("Need at least two eligible groups")
        # Preserve the original experiment's intervening 546-frame stream.
        # Small verification runs use the same leading draws in both subsets.
        counts = rng.multinomial(k, np.full(k, 1/k), size=max(2000, draws))
        if label is None:
            continue
        block = np.zeros((1+k+draws, len(group_names)), dtype=np.int32)
        block[0, valid] = 1
        block[1:k+1, valid] = 1-np.eye(k, dtype=np.int32)
        block[k+1:, valid] = counts[:draws]
        subsets[label] = dict(start=sum(map(len, parts)), groups=k, frames=int(sizes[valid].sum()),
                              group_names=[group_names[i] for i in valid],
                              group_sizes=sizes[valid].tolist())
        parts.append(block)
    return by_frame, np.vstack(parts), subsets


def _tied_runs(scores, frames, copies):
    """Split tied rows from the same frame into ordered blocks for each copy."""
    tied = (np.diff(scores) == 0) & (np.diff(frames) == 0)
    if not tied.any():
        return np.arange(len(scores)), np.array([], int), np.array([], int)
    starts = np.flatnonzero(np.r_[True, ~tied, True])
    pieces, slots, ordinal = [], [], []
    cursor = end = 0
    for i in np.flatnonzero(np.diff(starts) > 1):
        a, b = starts[i:i+2]
        pieces.append(np.arange(end, a))
        cursor += a-end
        pieces.append(np.tile(np.arange(a, b), copies))
        slots.append(np.arange(cursor, cursor+copies*(b-a)))
        ordinal.append(np.repeat(np.arange(copies), b-a))
        cursor += copies*(b-a)
        end = b
    pieces.append(np.arange(end, len(scores)))
    return np.concatenate(pieces), np.concatenate(slots), np.concatenate(ordinal)


def _integrals(events, group_ids, draws, total):
    """Exact VOC precision envelope using only ranks at true positives."""
    result = np.zeros((len(draws), len(metric.THRESHOLDS)))
    if not events:
        return result
    scores, frames, states = (np.concatenate(items) for items in zip(*events))
    rank = np.argsort(-scores, kind="stable")
    index, slots, ordinal = _tied_runs(scores[rank], frames[rank], int(draws.max()))
    states, owner = states[rank[index]], group_ids[frames[rank[index]]]
    usable = states >= 0
    hits = [np.flatnonzero(column == 1) for column in states.T]
    ignored = not usable.all()
    # Untied repeated TPs have increasing precision. Their last precision
    # dominates earlier copies in the envelope, so they can be handled once.
    for start in range(0, len(draws), 32):
        batch = slice(start, start+32)
        w = draws[batch, owner]
        w[:, slots] = w[:, slots] > ordinal
        if not ignored:
            ranks = w.cumsum(axis=1, dtype=np.int32)
        for t, keep in enumerate(hits):
            if ignored:
                ranks = (w * usable[:, t]).cumsum(axis=1, dtype=np.int32)
            mass = w[:, keep]
            precision = mass.cumsum(axis=1, dtype=np.int32) / np.maximum(1, ranks[:, keep])
            envelope = np.maximum.accumulate(precision[:, ::-1], axis=1)[:, ::-1]
            result[batch, t] = (mass*envelope).sum(axis=1)*100/np.maximum(1, total[batch])
    return result


def rescore(truth, predicted, sizes, by_frame, draws):
    """Return AP, class APs, AP50 and AP75 for each row of group counts."""
    if not truth or truth.keys() != predicted.keys() or by_frame.keys() != truth.keys():
        raise ValueError("Need exactly one response per annotation file")
    names = sorted(truth)
    group_ids = np.array([by_frame[s] for s in names])
    if (draws.ndim != 2 or not np.issubdtype(draws.dtype, np.integer) or not len(draws)
            or not np.issubdtype(group_ids.dtype, np.integer) or group_ids.min() < 0
            or group_ids.max() >= draws.shape[1] or draws.min() < 0):
        raise ValueError("Invalid group multiplicities")
    draws = draws.astype(np.int32, copy=False)
    n = len(metric.CLASSES)
    counts = np.zeros((draws.shape[1], n), dtype=np.int32)
    present = np.zeros_like(counts)
    events = [[] for _ in range(n)]
    for i, stem in enumerate(names):
        gt, dt = metric._rows(truth[stem], True), metric._rows(predicted[stem], False)
        gt, dt = metric._filter(gt, dt, sizes[stem])
        dt = dt[:metric.LIMITS[-1]]
        dt = dt[np.argsort(-dt[:, 4], kind="stable")]
        for j in range(n):
            labels = gt[gt[:, 5] == j+1]
            counts[group_ids[i], j] += len(labels)
            present[group_ids[i], j] += bool(len(labels))
            ranked = dt[dt[:, 5] == j+1]
            if len(ranked):
                events[j].append((ranked[:, 4], np.full(len(ranked), i), metric._match(labels, ranked)))
    support = draws @ present
    total = draws @ counts
    weights = support.sum(axis=1)
    if np.any(weights == 0):
        raise ValueError("Empty resample after ignored-region filtering")
    raw = np.stack([_integrals(e, group_ids, draws, total[:, j]) for j, e in enumerate(events)], axis=1)
    pooled = (raw*support[:, :, None]).sum(axis=1)/weights[:, None]
    return np.column_stack((pooled.mean(axis=1), raw.mean(axis=2), pooled[:, 0], pooled[:, 5]))


def summarize(scores, subset):
    """Use a single fixed baseline for all three seeds within a given draw."""
    seen = subset["groups"]
    output = {key: dict(zip(METRICS, values[:, 0].mean(axis=0).tolist()))
              for key, values in scores.items()}
    for key in CONTROLS:
        per_seed = scores["cross"]-scores[key]
        change = per_seed.mean(axis=0)
        leave_one = change[1:seen+1]
        q = np.quantile(change[seen+1:], [.025, .975], axis=0)
        table = {}
        for j, name in enumerate(METRICS):
            table[name] = dict(delta=float(change[0, j]), seeds=per_seed[:, 0, j].tolist(),
                               percentile95=q[:, j].tolist(),
                               leave_one_out=[float(leave_one[:, j].min()), float(leave_one[:, j].max())])
        output["cross-"+key] = table
    return output


def _load(folder, mode, seed, sizes, manifest):
    report = json.loads((folder/"report.json").read_bytes())
    path = folder/"predictions.jsonl"
    if (report["mode"] != mode or report["seed"] != seed or report["manifest"] != manifest
            or report["predictions"] != _sha(path)):
        raise ValueError(f"Unexpected run or changed responses in {folder.name}")
    predictions = {}
    with path.open("rb") as stream:
        for record in map(json.loads, stream):
            name = record["name"]
            if name in predictions or name not in sizes or tuple(record["size"]) != sizes[name]:
                raise ValueError(f"Unexpected or repeated frame {name}")
            predictions[name] = record["rows"]
    return predictions, report


def run(root, pilot21, pilot22, draws=2000, seed=20261214):
    frames = data17.read_split(root, "val")
    train = sorted(p.stem for p in (root/"VisDrone2019-DET-train/annotations").glob("*.txt"))
    if len(train) != 6471 or len(frames) != 548:
        raise ValueError("Expected complete train names and validation pairs")
    src = pilot21/"val/manifest.json"
    manifest = json.loads(src.read_bytes())["images"]
    images, sizes, truth = {}, {}, {}
    for frame in frames:
        key = frame.name
        truth[key] = frame.rows
        images[key] = _sha(frame.path)
        with Image.open(frame.path) as im:
            sizes[key] = im.size
        if images[key] != manifest[key]["image"] or sizes[key] != tuple(manifest[key]["size"]):
            raise ValueError(f"Changed validation image {key}")
    by_frame, counts, subsets = samples(images, train, draws, seed)
    if [v["frames"] for v in subsets.values()] != [548, 520]:
        raise ValueError("Unexpected overlap between train and validation sequences")
    runs, scores = {}, {}
    for mode in METHODS:
        results = []
        for candidate in (None,) if mode in ("nms", "weighted") else SEEDS:
            label = mode if candidate is None else f"{mode}-{candidate}"
            path = (pilot21 if mode == "nms" else pilot22)/"eval"/label
            print(f"Rescoring {label}", file=sys.stderr, flush=True)
            rows, spec = _load(path, mode, candidate, sizes, _sha(src))
            matrix = rescore(truth, rows, sizes, by_frame, counts)
            metric_row = spec["metrics"]
            expected = [metric_row["ap"], *(metric_row["per_class"][str(k)]["ap"] for k in range(1, 11)),
                        metric_row["ap50"], metric_row["ap75"]]
            if not np.allclose(matrix[0], expected, atol=1e-10, rtol=0.):
                raise ValueError(f"Inconsistent original score for {label}")
            runs[label] = spec["predictions"]
            results.append(matrix)
            del rows
        scores[mode] = np.stack(results)
    tables = {}
    for label, info in subsets.items():
        first = info["start"]
        block = slice(first, first+1+info["groups"]+draws)
        tables[label] = summarize({key: value[:, block] for key, value in scores.items()}, info)
    return dict(seed=seed, seeds=list(SEEDS), draws=draws, prediction_sha256=runs, subsets=subsets,
                multiplicities_sha256=hashlib.sha256(counts.astype("<i4").tobytes()).hexdigest(), tables=tables)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "pilot21", "pilot22", "output"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261214)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output file")
    result = run(args.root, args.pilot21, args.pilot22, args.draws, args.seed)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
