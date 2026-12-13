"""Paired Pilot 10 development comparison. Run train and evaluate in separate processes."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from volokitin_vision.datasets import load_dataset
from volokitin_vision.evaluation import average_precision, match
from .pilot05 import counts, cutoff, events


def measure(frames, categories, predicted, shared=None):
    truth = {f.image_id: f.boxes for f in frames}
    rows = {i: predicted[i] for i in truth}
    ap = average_precision(truth, rows, categories, max_detections=500)
    track = [events(f, rows[f.image_id]) for f in frames]
    operating = cutoff(track, .5, floor=0.)
    ranks = {str(k): sum(len(match([b for _, b in f.boxes], rows[f.image_id][:k], .5)[0])
                         for f in frames) for k in (10, 50, 100, 500)}
    return dict(**ap, fixed=counts(track, .25), matched=counts(track, operating),
                pooled_threshold=counts(track, operating if shared is None else shared),
                all_candidates=counts(track, 0.), hit=ranks)


def summarize(data, predicted):
    total = measure(data.valid, data.categories, predicted)
    groups = {}
    for frame in data.valid:
        label = dict(frame.groups)["group_id"]
        groups.setdefault(label, []).append(frame)
    threshold = total["matched"]["score_exclusive"]
    by_group = {k: measure(frames, data.categories, predicted, threshold) for k, frames in groups.items()}
    return total, by_group


def _save(path, obj):
    with path.open("x", encoding="utf-8") as file:
        json.dump(obj, file, indent=2, allow_nan=False)
        file.write("\n")


def compare(frames, results, metrics):
    """Compare the identities of matched annotations, not just net counts."""
    hits = {}
    for key, predicted in results.items():
        thresholds = {"fixed": .25, "all_candidates": 0., "matched": metrics[key]["matched"]["score_exclusive"]}
        hits[key] = {point: set() for point in thresholds}
        for frame in frames:
            row = events(frame, predicted[frame.image_id])
            for point, threshold in thresholds.items():
                hits[key][point].update((frame.image_id, ann) for ann, score in row["hits"] if score > threshold)
    changes = {}
    for name in results:
        if name == "baseline":
            continue
        changes[name] = {}
        for point, new in hits[name].items():
            old = hits["baseline"][point]
            changes[name][point] = dict(common=len(old & new), gained=sorted(new-old), lost=sorted(old-new))
    return changes


def locked_inputs(detector, reference=None, frames=None):
    """Optional exact replay of the archived Pilot 09 experiment."""
    from . import geometry10
    from .rank10 import _identity, sha

    if sha(detector) != geometry10.MODEL:
        raise ValueError("Frozen Pilot 09 detector changed")
    if reference is not None and (sha(reference) != geometry10.PREDICTIONS
                                  or _identity(frames) != geometry10.FRAMES):
        raise ValueError("Frozen Pilot 09 reference or validation data changed")


def evaluate(args, data):
    from .detail09 import _identity, _pixels
    from .rank10 import METHODS, frozen, load_heads, predict, sha

    model = frozen(args.detector, data.train)
    heads = load_heads(args.heads, args.detector, data.train)
    results = {key: {} for key in METHODS}
    for i, frame in enumerate(data.valid):
        for key, detections in predict(model, heads, _pixels(frame)).items():
            results[key][frame.image_id] = detections
        print(f"Frame {i+1}/{len(data.valid)}", flush=True)

    totals = {}
    for name in METHODS:
        folder = args.output / name
        folder.mkdir()
        log = folder / "predictions.jsonl"
        with log.open("x", encoding="utf-8") as file:
            for frame in data.valid:
                row = dict(image_id=frame.image_id, pixel_sha256=frame.pixel_sha256,
                           detections=[asdict(d) for d in results[name][frame.image_id]])
                print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=file)
        if name == "baseline" and sha(log) != sha(args.reference):
            raise ValueError("Pilot 09 replay differs. Do not compare these results.")
        metrics, groups = summarize(data, results[name])
        totals[name] = metrics
        report = dict(method=name, device="cpu", detector_sha256=sha(args.detector),
                      heads_sha256=sha(args.heads) if name in {"binary", "quality"} else None,
                      views=2 if name in {"mirror", "agreement", "fusion"} else 1,
                      train_sha256=_identity(data.train), evaluation_sha256=_identity(data.valid),
                      predictions_sha256=sha(log), metrics=metrics, groups=groups)
        _save(folder / "report.json", report)
        print(name, metrics["ap_small"], metrics["hit"], flush=True)
    _save(args.output / "changes.json", compare(data.valid, results, totals))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "evaluate"))
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--detector", required=True, type=Path, help="Frozen Pilot 09 detail checkpoint")
    parser.add_argument("--heads", type=Path, help="Paired ranking checkpoint for evaluation")
    parser.add_argument("--reference", type=Path, help="Original baseline predictions.jsonl for evaluation")
    parser.add_argument("--locked", action="store_true", help="Require the exact archived Pilot 09 inputs")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.action == "train" and (args.heads or args.reference):
        parser.error("Use --heads and --reference only for evaluation")
    if args.action == "evaluate" and (not args.heads or not args.reference):
        parser.error("Evaluation requires --heads and --reference")
    import torch

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if args.action == "train":
        from .rank10 import train_heads
        from volokitin_vision.datasets.coco import _load_split
        categories, train = _load_split((args.dataset / "train").resolve(strict=True))
        _classes(categories)
        if args.locked:
            locked_inputs(args.detector)
        args.output.mkdir(parents=True, exist_ok=False)
        spec = train_heads(args.detector, train, args.output / "model.pt")
        _save(args.output / "report.json", spec)
    else:
        data = load_dataset(args.dataset, require_groups=True)
        _classes(data.categories)
        if any("group_id" not in dict(f.groups) for f in data.valid):
            parser.error("Validation needs group_id for the location breakdown")
        if args.locked:
            locked_inputs(args.detector, args.reference, data.valid)
        args.output.mkdir(parents=True, exist_ok=False)
        evaluate(args, data)


def _classes(categories):
    if [(c.category_id, c.name) for c in categories] != [(1, "person")]:
        raise ValueError("Expected person, ID 1")


if __name__ == "__main__":
    main()
