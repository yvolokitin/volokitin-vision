"""Estimate deployment thresholds on separate VisDrone train frames, then replay native predictions."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from volokitin_vision import load_model
from volokitin_vision.detectors.field.net import digest

from . import evidence31, vismetric17
from .field32_eval import select
from .pilot05 import counts, events


def panel(root):
    # The first ten per prefix are used for checkpoint/decoder selection.
    # This additional sample shares prefixes, but never individual frames.
    seen = Counter()
    result = []
    for f in select(root, "internal", None):
        key = f.name.split("_")[0]
        seen[key] += 1
        if 10 < seen[key] <= 30:
            result.append(f)
    if not result:
        raise ValueError("Missing calibration data")
    return result


def events_for_image(frame, det, size):
    source = np.asarray(
        [[a, b, c - a, d - b, s, 1, -1, -1] for a, b, c, d, s in det], float
    ).reshape(-1, 8)
    gt, dt = vismetric17._filter(
        np.asarray(frame.rows, float).reshape(-1, 8), source, size
    )
    people = gt[np.isin(gt[:, 5], (1, 2))]
    state = vismetric17._match(people, dt)[:, 0]
    return (
        int(np.sum(people[:, 4] == 1)),
        dt[state == 1, 4].tolist(),
        dt[state == 0, 4].tolist(),
    )


def lock(frames):
    count = sum(a for a, _, _ in frames)
    tp_scores = np.asarray([v for _, xs, _ in frames for v in xs])
    fp_scores = np.asarray([v for _, _, xs in frames for v in xs])
    if not count:
        raise ValueError("Empty calibration ground truth")
    curve = []
    for threshold in range(101):
        score = threshold / 100.0
        tp = int((tp_scores > score).sum())
        fp = int((fp_scores > score).sum())
        curve.append(
            {
                "score": score,
                "tp": tp,
                "fp": fp,
                "fn": count - tp,
                "precision": tp / max(1, tp + fp),
                "recall": tp / count,
                "f1": 2 * tp / (count + tp + fp),
            }
        )
    f1 = max(curve, key=lambda m: (m["f1"], m["precision"], m["score"]))
    precise = max(
        (m for m in curve if m["precision"] >= 0.85 and m["tp"] >= 30),
        key=lambda m: (m["recall"], m["precision"], m["score"]),
        default=None,
    )
    budget = min(
        (m for m in curve if m["fp"] <= 0.5 * len(frames)), key=lambda m: m["score"]
    )
    return {"f1": f1, "precise": precise, "budget": budget, "curve": curve}


def calibrate(root, checkpoint, device, output):
    output.mkdir(parents=True, exist_ok=False)
    model = load_model("field", checkpoint=checkpoint, device=device)
    if [c.name for c in model.categories] != ["person"]:
        raise ValueError("Expected person only")
    selection = panel(root)
    report = {
        "source": model.adapter.weights_sha256,
        "recipe": model.adapter.recipe,
        "frames": [f.name for f in selection],
        "rule": "IoU 0.50, exclusive threshold, step 0.01. F1, precision >= 0.85 with >= 30 TP, FP/frame <= 0.5.",
    }
    (output / "plan.json").write_text(json.dumps(report, indent=2))
    results = []
    path = output / "predictions.jsonl"
    with path.open("x") as out:
        for i, f in enumerate(selection, 1):
            with Image.open(f.path) as im:
                image = im.convert("RGB")
            det = [[*p.xyxy, p.score] for p in model.adapter.predict_frame(image, 0)]
            results.append(events_for_image(f, det, image.size))
            print(
                json.dumps(
                    {"name": f.name, "size": image.size, "rows": det}, allow_nan=False
                ),
                file=out,
            )
            if i % 20 == 0:
                print(i, len(selection), flush=True)
    stats = lock(results)
    report["predictions_sha256"] = digest(path)
    report["settings"] = stats
    (output / "report.json").write_text(json.dumps(report, allow_nan=False, indent=2))
    print({k: v for k, v in stats.items() if k != "curve"}, flush=True)


def replay(selection, calibrated, report):
    """Rebuild the decision from the stored calibration predictions before scoring."""
    path = calibrated / "predictions.jsonl"
    if report["predictions_sha256"] != digest(path):
        raise ValueError("Calibration predictions changed")
    if report["frames"] != [f.name for f in selection]:
        raise ValueError("Changed calibration frames")
    observations = []
    with path.open() as stream:
        for frame, line in zip(selection, stream, strict=True):
            row = json.loads(line)
            if row["name"] != frame.name:
                raise ValueError("Unexpected calibration image")
            observations.append(events_for_image(frame, row["rows"], row["size"]))
    expected = lock(observations)
    if report["settings"] != expected:
        raise ValueError("Calibration settings differ from replay")
    return expected


def evaluate(root, data, native, calibrated, checkpoint):
    report = json.loads((calibrated / "report.json").read_text())
    settings = replay(panel(root), calibrated, report)
    model = load_model("field", checkpoint=checkpoint, device="cpu")
    manifest = json.loads((native / "report.json").read_text())
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if (
        digest(checkpoint) != report["source"]
        or ckpt["source_sha256"] != manifest["sha256"]
        or report["recipe"] != manifest["recipe"]
        or model.adapter.recipe != manifest["recipe"]
    ):
        raise ValueError("Settings do not match evaluated weights")
    cohorts = evidence31.cohorts(data)
    path = native / "predictions.bin"
    if (
        "predictions_sha256" in manifest
        and digest(path) != manifest["predictions_sha256"]
    ):
        raise ValueError("Native predictions changed")
    raw = path.read_bytes()
    if "predictions_sha256" not in manifest:
        # Older measurements recorded only the full metric vector. Reproduce
        # it before replaying their detections at a new operating point.
        original = json.loads(json.dumps(evidence31.summarize(cohorts, raw)))
        if original != manifest["native"]:
            raise ValueError("Original native scores could not be reproduced")
    ds = evidence31.unpack(cohorts, raw)
    summary = {}
    for domain, split in cohorts.items():
        track = [events(f, ds[domain][f.image_id]) for f in split.valid]
        summary[domain] = {
            name: counts(track, row["score"])
            for name, row in settings.items()
            if name != "curve" and row is not None
        }
    with (calibrated / "native.json").open("x") as out:
        json.dump(summary, out, indent=2, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "output", "checkpoint", "data", "native"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--device", default="mps")
    torch.set_num_threads(1)
    args = parser.parse_args()
    if not (args.output / "report.json").exists():
        calibrate(args.root, args.checkpoint, args.device, args.output)
    evaluate(args.root, args.data, args.native, args.output, args.checkpoint)
