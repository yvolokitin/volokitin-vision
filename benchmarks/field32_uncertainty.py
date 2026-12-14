"""Paired, prefix-cluster bootstrap for two frozen VV Field prediction files.

Use only when multiple groups are available. This estimates variation across
prefixes conditional on the trained checkpoints, not across training seeds.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from . import vismetric17 as metric


def events(truth, records, groups):
    """Match once per image. Copies of an event share its score and outcome."""
    keys = sorted(set(groups.values()))
    if truth.keys() != records.keys() or truth.keys() != groups.keys() or not truth:
        raise ValueError("Unpaired inputs")
    count = np.zeros((len(metric.CLASSES), len(keys), 2), dtype=np.int64)
    parts = [[] for _ in metric.CLASSES]
    for name in sorted(truth):
        row = records[name]
        gt, pred = metric._filter(
            metric._rows(truth[name], True),
            metric._rows(row["rows"], False),
            row["size"],
        )
        pred = pred[:500]
        index = keys.index(groups[name])
        for i, chunks in enumerate(parts):
            labels = gt[gt[:, 5] == i + 1]
            count[i, index] += (len(labels), int(bool(len(labels))))
            found = pred[pred[:, 5] == i + 1]
            if not len(found):
                continue
            ranked = found[np.argsort(-found[:, 4], kind="stable")]
            chunks.append(
                (
                    ranked[:, 4],
                    metric._match(labels, ranked),
                    np.full(len(found), index),
                )
            )
    ranks = []
    for chunks in parts:
        by_iou = []
        if chunks:
            scores, states, ids = map(np.concatenate, zip(*chunks))
            order = np.argsort(-scores, kind="stable")
            ids = ids[order]
            for state in states[order].T:
                keep = state >= 0
                locations = np.flatnonzero(state[keep] == 1)
                # Predictions below every true positive cannot change AP.
                end = locations[-1] + 1 if len(locations) else 0
                by_iou.append((ids[keep][:end], locations))
        ranks.append(by_iou)
    return count, ranks


def weighted(packed, multiplicity):
    """Recompute DET AP without copying ranked boxes for repeated prefixes."""
    count, ranks = packed
    totals = (count * multiplicity[None, :, None]).sum(axis=1)
    if not totals[:, 1].sum():
        raise ValueError("Bootstrap draw has no evaluable classes")
    total = 0.0
    for (n, images), by_iou in zip(totals, ranks, strict=True):
        if not n:
            continue
        for groups, hits in by_iou:
            if not len(hits):
                continue
            w = multiplicity[groups]
            positives = w[hits]
            precision = np.cumsum(positives) / np.maximum(1, np.cumsum(w)[hits])
            envelope = np.maximum.accumulate(precision[::-1])[::-1]
            total += images * (envelope @ positives) / n
    return 100 * total / (totals[:, 1].sum() * len(metric.THRESHOLDS))


def evaluate(root, folder, resamples, output):
    from .rank32_holdout import heldout

    frames = [f for f, _ in heldout(root)]
    truth = {f.name: f.rows for f in frames}
    groups = {name: name.split("_")[0] for name in truth}
    keys = sorted(set(groups.values()))
    if len(keys) < 2 or resamples < 100:
        raise ValueError("Expected multiple prefixes and at least 100 draws")
    seed = 20261214
    draws = np.random.default_rng(seed).multinomial(
        len(keys), [1 / len(keys)] * len(keys), size=resamples
    )
    report = {"prefixes": keys, "images": len(frames), "seed": seed, "runs": []}
    vectors = []
    for run in folder:
        source = run / "predictions.jsonl"
        with source.open() as stream:
            rows = [json.loads(line) for line in stream]
        records = {row["name"]: row for row in rows if row["name"] in truth}
        if len(rows) != 548 or len({r["name"] for r in rows}) != len(rows):
            raise ValueError("Expected all original validation records")
        packed = events(truth, records, groups)
        scores = metric.score(
            truth,
            {key: r["rows"] for key, r in records.items()},
            image_sizes={key: r["size"] for key, r in records.items()},
        )
        original = weighted(packed, np.ones(len(keys), dtype=np.int64))
        if abs(scores["ap"] - original) > 1e-8:
            raise ValueError("Weighted estimator disagrees with unweighted AP")
        vector = np.array([weighted(packed, d) for d in draws])
        vectors.append(vector)
        entry = {
            "label": run.name,
            "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "ap": original,
            "ap50": scores["ap50"],
            "interval": np.quantile(vector, [0.025, 0.975]).tolist(),
        }
        print(entry, flush=True)
        report["runs"].append(entry)
    delta = vectors[1] - vectors[0]
    report["difference"] = report["runs"][1]["ap"] - report["runs"][0]["ap"]
    report["interval"] = np.quantile(delta, [0.025, 0.975]).tolist()
    report["draws"] = resamples
    print(report["difference"], report["interval"])
    with output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--runs", nargs=2, type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=2000)
    args = parser.parse_args()
    evaluate(args.root, args.runs, args.draws, args.output)
