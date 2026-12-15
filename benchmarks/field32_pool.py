"""Reproduce the 81-frame Field comparison and paired group intervals offline.

Run python -m benchmarks.field32_pool with the Pilot 09 data directory,
the Pilot 18 compare directory and both original Field native-fast runs.
Reads frozen frame predictions only. AP and its differences are in points.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from volokitin_vision.evaluation import average_precision
from volokitin_vision.evaluation.ap import _RECALL, _THRESHOLDS
from volokitin_vision.tiling import iou

from . import baselines18 as base
from . import collect, evidence31
from .pilot05 import counts, events

RF = "RF-DETR Small"
CONTROLS = {"rf": RF, "rf640": RF, "h2": "H2-DETR-S", "ec": "EdgeCrafter ECDet-S"}
# SHA-256 over 12 binary manifest digests, in control then domain order.
CONTROL_SHA = "73a5898dd3062e32b16e5025d2f239732bef68f3dc766f79a20328432fe8ad73"
# Each pair pins the original plan.json (including checkpoint) and predictions.bin.
FIELD = {
    "General": (
        "f9f3bccc0a48d78d76da5c73181114577f79be8886b3de0cb781001263e7deaa",
        "644ec78ce235ef3aefd382abb514cdf39b82bc0cde9471f05761f4e4bc2d1128",
    ),
    "Mixed": (
        "d7a09de5b8a100f38a1cbd4e3081e9bb7f001ed6c8a38650df6ffcaa8c14b79a",
        "e8f3ea3cf13c18440cd2e1d8b594f854724d83cc8b91fdc5bb85b70d772bdbc5",
    ),
}
HEADER = (
    "model,mode,frames,gt,max_dets,ap,ap50,ap75,ap_small,score_exclusive,"
    "tp,fp,fn,precision_pct,recall_pct,checkpoint_sha256"
)
SEED, DRAWS = 20261214, 2000
LIMIT = evidence31.LIMIT


def controls(root, data):
    digest = hashlib.sha256()
    records = {}
    for source, name in CONTROLS.items():
        for domain, cohort in data.items():
            path = root / source / domain
            meta = json.loads((path / "manifest.json").read_bytes())
            checksum = meta.pop("manifest_sha256")
            digest.update(bytes.fromhex(checksum))
            if (
                checksum != collect._digest(meta)
                or meta["config"] != base.config(source)
                or meta["weights_sha256"] != base.WEIGHTS[source]
                or meta["max_detections_per_frame"] != LIMIT
                or meta["max_detections_per_input"] != 300
            ):
                raise ValueError(f"Unexpected control manifest: {path}")
            for f, m in zip(cohort.valid, meta["frames"], strict=True):
                if (
                    (f.image_id, f.pixel_sha256) != (m["image_id"], m["pixel_sha256"])
                    or dict(f.groups) != m["groups"]
                    or list(f.annotation_ids) != m["annotation_ids"]
                    or [[c, list(b)] for c, b in f.boxes] != m["truth_xyxy"]
                ):
                    raise ValueError(f"Changed cohort: {path}")
            raw = hashlib.sha256()
            with (path / "frames.jsonl").open("rb") as stream:
                for line in stream:
                    raw.update(line)
                    row = json.loads(line)
                    key = (domain, row["image_id"])
                    mode = row["method"]
                    pred = records.setdefault((name, mode), {})
                    if (
                        row["repeat"] != 0
                        or mode not in meta["method_order"]
                        or key in pred
                    ):
                        raise ValueError(f"Unexpected record: {mode} {key}")
                    pred[key] = [base._detection(t) for t in row["detections"]]
            if raw.hexdigest() != meta["frames_sha256"]:
                raise ValueError(f"Changed predictions: {path}")
    if digest.hexdigest() != CONTROL_SHA:
        raise ValueError("Unexpected set of control runs")
    for source, size in (
        ("rf", 512),
        ("rf640", 640),
        ("rf", 768),
        ("rf", 1024),
        ("h2", 640),
        ("ec", 640),
    ):
        name, mode = CONTROLS[source], f"grid-{size}"
        yield name, mode, base.WEIGHTS[source], records.pop((name, mode))


def field(folder, variant, data):
    plan = (folder / "plan.json").read_bytes()
    raw = (folder / "predictions.bin").read_bytes()
    if tuple(hashlib.sha256(b).hexdigest() for b in (plan, raw)) != FIELD[variant]:
        raise ValueError(f"Unexpected {variant} plan or predictions")
    unpacked = evidence31.unpack(data, raw)
    pred = {(d, k): ds for d, subset in unpacked.items() for k, ds in subset.items()}
    return f"VV Field {variant} R50", "fast", json.loads(plan)["sha256"], pred


def prepare(frames, pred, ids):
    """Match once per frame. Keep the evaluator's stable frame and score tie order."""
    if pred.keys() != frames.keys():
        raise ValueError("Wrong set of frames")
    scores, groups, hits = [], [], []
    for key in sorted(frames):
        frame = frames[key]
        if len(pred[key]) > LIMIT:
            raise ValueError(f"Frame cap exceeded: {key}")
        used = np.zeros((len(_THRESHOLDS), len(frame.boxes)), bool)
        previous = 1.0
        for det in pred[key]:
            x, y, r, b = det.xyxy
            if (
                (det.category_id, det.name) != (1, "person")
                or not 0 < det.score <= previous
                or not 0 <= x < r <= frame.width
                or not 0 <= y < b <= frame.height
            ):
                raise ValueError(f"Invalid detection or score order: {key}")
            previous = det.score
            scores.append(det.score)
            groups.append(ids[key])
            matched = np.zeros(len(_THRESHOLDS), bool)
            overlaps = ((iou(gt, det.xyxy), i) for i, (_, gt) in enumerate(frame.boxes))
            for overlap, index in sorted(overlaps, reverse=True):
                if overlap < _THRESHOLDS[0]:
                    break
                mask = (_THRESHOLDS <= overlap) & ~matched & ~used[:, index]
                matched |= mask
                used[:, index] |= mask
            hits.append(matched)
    order = np.argsort(-np.asarray(scores), kind="stable")
    ranked = np.asarray(hits, bool).reshape(-1, len(_THRESHOLDS))[order]
    return np.asarray(groups, int)[order], [np.flatnonzero(col) for col in ranked.T]


def weighted_ap(prepared, weights, totals):
    """Replicate each ranked detection by its group multiplicity. Omit zero weights."""
    groups, matches = prepared
    counts = weights[groups]
    size = weights @ totals
    if size <= 0:
        raise ValueError("Draw without ground truth")
    ranks = counts.cumsum()
    values = []
    for indices in matches:
        positives = counts[indices]
        hits = positives.cumsum()
        precision = hits / np.maximum(1, ranks[indices])
        precision[positives == 0] = 0
        envelope = np.maximum.accumulate(precision[::-1])[::-1]
        values.append(
            np.append(envelope, 0)[np.searchsorted(hits / size, _RECALL)].mean()
        )
    return np.asarray(values)


def resample(sizes):
    """First the original panel, then one omission per group, then paired draws."""
    rng = np.random.default_rng(SEED)
    draws = [rng.multinomial(n, [1 / n] * n, DRAWS) for n in sizes]
    n = sum(sizes)
    return np.vstack([np.ones(n, int), 1 - np.eye(n, dtype=int), np.hstack(draws)])


def intervals(scores, group_count):
    result = {}
    for name in scores.keys() - {RF}:
        delta = scores[name] - scores[RF]
        bounds = np.quantile(delta[group_count + 1 :], [0.025, 0.975])
        result[name] = {"delta": delta[0], "percentile_95": bounds.tolist()}
    return result


def evaluate(args):
    data = evidence31.cohorts(args.data)
    frames = {(d, f.image_id): f for d, group in data.items() for f in group.valid}
    truth = {key: f.boxes for key, f in frames.items()}
    groups = {k: (k[0], str(dict(f.groups)["group_id"])) for k, f in frames.items()}
    strata = [sorted({g for g in groups.values() if g[0] == d}) for d in data]
    names = [g for subset in strata for g in subset]
    ids = {k: names.index(group) for k, group in groups.items()}
    totals = np.zeros(len(names), int)
    for key, boxes in truth.items():
        totals[ids[key]] += len(boxes)
    sizes = list(map(len, strata))
    if (len(frames), totals.sum(), sizes) != (81, 771, [2, 2, 15]):
        raise ValueError("Unexpected groups or labels")
    weights = resample(sizes)
    scores, rows = {}, []
    models = list(controls(args.controls, data))
    models.extend(field(getattr(args, v.lower()), v, data) for v in FIELD)
    for name, mode, sha, pred in models:
        ranked = prepare(frames, pred, ids)
        values = weighted_ap(ranked, weights[0], totals)
        q = average_precision(
            truth, pred, data["native8"].categories, max_detections=LIMIT
        )
        if not np.allclose(
            [values.mean(), values[0]], [q["ap"], q["ap50"]], atol=1e-12, rtol=0
        ):
            raise ValueError(f"AP rank check failed: {name} {mode}")
        if mode in ("fast", "grid-1024"):
            scores[name] = np.array(
                [weighted_ap(ranked, w, totals).mean() * 100 for w in weights]
            )
        fixed = counts([events(f, pred[k]) for k, f in frames.items()], 0.25)
        metrics = (q["ap"], q["ap50"], values[5], q["ap_small"])
        rows.append(
            [
                name,
                mode,
                len(frames),
                fixed["gt"],
                LIMIT,
                *(f"{v * 100:.8f}" for v in metrics),
                0.25,
                fixed["tp"],
                fixed["fp"],
                fixed["fn"],
                f"{fixed['precision'] * 100:.8f}",
                f"{fixed['recall'] * 100:.8f}",
                sha,
            ]
        )
    stats = {
        "seed": SEED,
        "draws": DRAWS,
        "names": names,
        "totals": totals.tolist(),
        "reference": RF + " grid-1024",
        "differences": intervals(scores, len(names)),
        "ap_points": {
            k: {
                "panel": v[0],
                "leave_one_out": v[1 : len(names) + 1].tolist(),
                "draws": v[len(names) + 1 :].tolist(),
            }
            for k, v in scores.items()
        },
    }
    return rows, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "controls", "general", "mixed", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    rows, stats = evaluate(args)
    with (args.output / "field32-pooled.csv").open(
        "x", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(HEADER.split(","))
        writer.writerows(rows)
    with (args.output / "field32-intervals.json").open("x", encoding="utf-8") as stream:
        json.dump(stats, stream, sort_keys=True, allow_nan=False)


if __name__ == "__main__":
    main()
