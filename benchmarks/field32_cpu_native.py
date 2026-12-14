"""Paired CPU inference on the 81 frozen person frames. Replay without the network."""

from __future__ import annotations

import argparse
import json
import platform
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

from volokitin_vision.datasets.coco import pixel_digest, read_frame
from volokitin_vision.detectors import Detection, field
from volokitin_vision.detectors.field import decode, grouped
from volokitin_vision.detectors.field.net import digest
from volokitin_vision.evaluation import average_precision

from . import baselines18, evidence31
from .field32_cpu import RECIPE
from .pilot05 import counts, events

CHECKPOINT = "828581bc4b27689e519eea2b78891e7dd496b0e8a1d685d55f4803553d1ae596"
METHODS = ("standard", "optimized")
SCORE = 0.25
SIZES = {"native8": 4, "uav": 32, "sea": 45}


def schedule(data):
    """Interleave same-domain pairs and reverse the order on every other frame."""
    pairs = []
    for domain, n in SIZES.items():
        frames = sorted(data[domain].valid, key=lambda x: x.pixel_sha256)
        if len(frames) != n:
            raise ValueError(f"Unexpected {domain} size")
        for i in range(0, n, 2):
            pairs.append(((i + 1) / n, domain, i, frames[i : i + 2]))
    for _, domain, i, frames in sorted(pairs):
        for j, frame in enumerate(frames):
            yield domain, frame, METHODS if (i + j) % 2 == 0 else METHODS[::-1]


def _write(path, obj):
    with path.open("x", encoding="utf-8") as file:
        json.dump(obj, file, allow_nan=False, indent=2)


def _identity(runs):
    return [
        {
            "domain": d,
            "id": f.image_id,
            "size": [f.width, f.height],
            "pixels": f.pixel_sha256,
            "order": list(order),
        }
        for d, f, order in runs
    ]


def _predict(adapter, image):
    # The unthresholded prefix also supplies AP, without a second network pass.
    start = time.perf_counter_ns()
    rows = adapter.predict_frame(image, 0.0)
    fixed = [r for r in rows if r.score > SCORE]
    elapsed = time.perf_counter_ns() - start
    if len(rows) > 500 or any(r.head_index != 0 for r in rows):
        raise ValueError("Unexpected person output")
    values = np.asarray([[*r.xyxy, r.score] for r in rows], np.float32).reshape(-1, 5)
    return values, elapsed, len(fixed)


def collect(root, checkpoint, output):
    data = evidence31.cohorts(root)
    runs = list(schedule(data))
    source = field.Detector(checkpoint, "cpu")
    if (
        source.weights_sha256 != CHECKPOINT
        or not source.person
        or source.recipe != RECIPE
        or source.step != 32000
    ):
        raise ValueError("Expected the frozen VV Field R50-person-fast checkpoint")
    optimized = source.optimize_cpu()
    models = dict(zip(METHODS, (source, optimized), strict=True))
    output.mkdir(parents=True, exist_ok=False)
    plan = {
        "checkpoint": source.weights_sha256,
        "recipe": source.recipe,
        "score_exclusive": SCORE,
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "threads": torch.get_num_threads(),
        "runs": _identity(runs),
        "warmup": "First panel frame once per method, excluded",
        "timing": "RGB in memory through predict_frame(score=0) and score > 0.25 filtering. No file I/O, image decode or metrics.",
        "source": {
            Path(p).name: digest(p)
            for p in (
                __file__,
                field.__file__,
                grouped.__file__,
                decode.__file__,
                evidence31.__file__,
                baselines18.__file__,
            )
        },
    }
    _write(output / "plan.json", plan)
    image = read_frame(runs[0][1].path)
    for model in models.values():
        _predict(model, image)
    print("Warmup completed", flush=True)
    with (output / "frames.jsonl").open("x", encoding="utf-8") as out:
        for i, (domain, frame, order) in enumerate(runs):
            image = read_frame(frame.path)
            if pixel_digest(image) != frame.pixel_sha256:
                raise ValueError("Frame changed after cohort verification")
            arrays, ns, fixed = {}, {}, {}
            stamp = datetime.now(UTC).isoformat()
            for key in order:
                arrays[key], ns[key], fixed[key] = _predict(models[key], image)
            file = output / f"{domain}-{frame.image_id}.npz"
            np.savez(file, **arrays)
            record = {
                "domain": domain,
                "id": frame.image_id,
                "start_utc": stamp,
                "ns": ns,
                "fixed": fixed,
                "sha256": digest(file),
            }
            out.write(json.dumps(record, allow_nan=False) + "\n")
            out.flush()
            print(
                i + 1,
                domain,
                frame.image_id,
                {k: round(v / 1e9, 3) for k, v in ns.items()},
                fixed,
                flush=True,
            )
    verify(root, output, write=True)


def timing(records):
    a, b = [np.array([r["ns"][k] / 1e9 for r in records]) for k in METHODS]
    return {
        "frames": len(records),
        "faster": int((a > b).sum()),
        "aggregate_ratio": float(a.sum() / b.sum()),
        "median_paired_ratio": float(np.median(a / b)),
        **{
            k: {
                "mean": float(v.mean()),
                "p50": float(np.median(v)),
                "p95": float(np.quantile(v, 0.95)),
                "sum": float(v.sum()),
            }
            for k, v in zip(METHODS, (a, b), strict=True)
        },
    }


def _metrics(data, predictions, domains):
    truth, boxes, tracks = {}, {}, []
    for name in domains:
        for frame in data[name].valid:
            key = (name, frame.image_id)
            ds = predictions[name][frame.image_id]
            truth[key] = frame.boxes
            boxes[key] = ds
            tracks.append(events(frame, ds))
    scores = average_precision(
        truth, boxes, data[domains[0]].categories, max_detections=500
    )
    tally = counts(tracks, SCORE)
    tally["fn"] = tally["gt"] - tally["tp"]
    return {**scores, "fixed": tally}


def verify(root, output, *, write=False):
    """Rebuild counters from all original float32 coordinates and the Pilot 31 wire format."""
    data = evidence31.cohorts(root)
    runs = list(schedule(data))
    plan = json.loads((output / "plan.json").read_text())
    if (
        plan["checkpoint"] != CHECKPOINT
        or plan["score_exclusive"] != SCORE
        or plan["runs"] != _identity(runs)
        or plan["recipe"] != RECIPE
        or plan["threads"] != 2
    ):
        raise ValueError("Changed panel, checkpoint, operating point or thread count")
    records = [
        json.loads(line) for line in (output / "frames.jsonl").read_text().splitlines()
    ]
    results = {k: {d: {} for d in data} for k in METHODS}
    for (domain, frame, order), record in zip(runs, records, strict=True):
        file = output / f"{domain}-{frame.image_id}.npz"
        if (
            record["id"] != frame.image_id
            or record["domain"] != domain
            or record["sha256"] != digest(file)
            or tuple(record["ns"]) != order
            or any(type(v) is not int or v <= 0 for v in record["ns"].values())
        ):
            raise ValueError("Invalid pair or timing")
        with np.load(file, allow_pickle=False) as archive:
            if tuple(archive.files) != order:
                raise ValueError("Missing or reordered methods")
            for key in order:
                rows = archive[key]
                if (
                    rows.dtype != np.float32
                    or rows.ndim != 2
                    or rows.shape[1] != 5
                    or len(rows) > 500
                    or not np.isfinite(rows).all()
                    or np.any(np.diff(rows[:, 4]) > 0)
                    or int((rows[:, 4] > SCORE).sum()) != record["fixed"][key]
                ):
                    raise ValueError("Invalid prediction array or fixed count")
                window = (0, 0, frame.width, frame.height)
                results[key][domain][frame.image_id] = [
                    Detection(1, "person", s, (x, y, r, b), 0, window)
                    for x, y, r, b, s in rows.tolist()
                ]
    report = {}
    for label in (*SIZES, "pooled"):
        domains = list(SIZES) if label == "pooled" else [label]
        report[label] = {
            "timing": timing([r for r in records if r["domain"] in domains])
        }
        for key in METHODS:
            report[label][key] = _metrics(data, results[key], domains)
    for key in METHODS:
        blob = evidence31.pack(data, results[key])
        target = output / (key + ".bin")
        if write:
            with target.open("xb") as file:
                file.write(blob)
        elif target.read_bytes() != blob:
            raise ValueError("Pilot 31 packet mismatch")
        report[key + "_pilot31"] = evidence31.summarize(data, blob)
    if write:
        _write(output / "summary.json", report)
    elif report != json.loads((output / "summary.json").read_text()):
        raise ValueError("Summary differs from independent replay")
    for label in (*SIZES, "pooled"):
        print(label, json.dumps(report[label], allow_nan=False))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--checkpoint", type=Path)
    action.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if args.verify:
        verify(args.root, args.output)
    else:
        collect(args.root, args.checkpoint, args.output)
