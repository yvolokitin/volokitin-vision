"""Pilot 09 single-device RF-DETR deployment reference on decoded RGB frames.

Run alone before any training jobs. The first repeat is used for quality
counts. All shuffled repeats contribute to timing. A quick check deliberately
uses only one frame per resolution and cannot estimate latency percentiles.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
from time import perf_counter

from volokitin_vision import load_model
from volokitin_vision.datasets.coco import _load_split, pixel_digest, read_frame
from volokitin_vision.evaluation import match

from .collect import _hardware, _runtime, _summary
from .protocol import locked, top_k


_GRID = dict(tile_size=1024, overlap=192, batch_size=4)
METHODS = {
    "whole-2048": dict(mode="whole", input_size=2048, batch_size=1),
    "grid-512": dict(mode="tiled", input_size=512, **_GRID),
    "grid-1024": dict(mode="tiled", input_size=1024, **_GRID),
    "context-512": dict(mode="context", input_size=512, **_GRID),
}
COHORTS = {"uav": (3840, 2160, 32), "native8": (7680, 4320, 4)}
SCORE = .25
IOU = .5
LIMIT = 500
SEED = 415


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _frames(root, name, quick):
    categories, frames = _load_split((root / name / "valid").resolve(strict=True))
    w, h, count = COHORTS[name]
    if ([(c.category_id, c.name) for c in categories] != [(1, "person")]
            or len(frames) != count
            or any((f.width, f.height) != (w, h) or not dict(f.groups).get("group_id") for f in frames)):
        raise ValueError(f"Expected {count} grouped {w}x{h} person frames for {name}")
    return frames[:1] if quick else frames


def _counts(frame, predictions):
    boxes = [b for _, b in frame.boxes]
    matched, extra, missed = match(boxes, predictions, IOU)
    small = {i for i, (x, y, r, b) in enumerate(boxes) if (r - x) * (b - y) < 1024}
    return dict(gt=len(boxes), tp=len(matched), fp=len(extra), fn=len(missed),
                small_gt=len(small), small_tp=len(small.difference(missed)))


def _request(model, image, method, cuda):
    model.adapter.synchronize()
    if cuda is not None:
        cuda.reset_peak_memory_stats()
    start = perf_counter()
    result = model.predict(image, classes=["person"], score=SCORE, iou=IOU, **METHODS[method])
    model.adapter.synchronize()
    cap_start = perf_counter()
    detections = top_k(result.detections, LIMIT)
    end = perf_counter()
    stats = result.stats
    if stats["retries"]:
        raise RuntimeError(f"Memory retry would change the reference batch size for {method}")
    # predict()'s synchronized clock starts after input normalization, before
    # planning. Include the same frame limit as Pilot 08. Disk IO, the initial
    # PIL copy, annotation matching and serialization are outside this scope.
    measured = stats["timings_ms"]["total"] + (end - cap_start) * 1000
    row = dict(method=method, latency_ms=measured, decoded_call_ms=(end - start) * 1000,
               detector_ms=stats["timings_ms"]["detector"], windows=len(stats["windows"]),
               batch_sizes=stats["batch_sizes"], before_cap=len(result.detections),
               gpu_peak_allocated_bytes=cuda.max_memory_allocated() if cuda is not None else None,
               gpu_peak_reserved_bytes=cuda.max_memory_reserved() if cuda is not None else None)
    return row, detections


def _summarize(rows, nframes, repeats):
    values = [r["latency_ms"] for r in rows]
    first = [r["counts"] for r in rows if r["repeat"] == 0]
    if len(first) != nframes or len(values) != nframes * repeats:
        raise ValueError("Missing reference measurements")
    timing = _summary(values)
    peaks = [r["gpu_peak_allocated_bytes"] for r in rows if r["gpu_peak_allocated_bytes"] is not None]
    return dict(samples=len(values), latency_ms=timing, fps=1000 / timing["mean"],
                gpu_peak_allocated_bytes=max(peaks, default=None),
                fixed={key: sum(c[key] for c in first) for key in first[0]})


def _measure(model, name, frames, warmup, repeats, stream, cuda, rng):
    by_method = {m: [] for m in METHODS}
    for i in range(warmup):
        frame = frames[i % len(frames)]
        with read_frame(frame.path) as rgb:
            for method in rng.sample(list(METHODS), len(METHODS)):
                _request(model, rgb, method, cuda)
    for repeat in range(repeats):
        print(f"reference {name} repeat {repeat+1}/{repeats}", flush=True)
        for frame in rng.sample(frames, len(frames)):
            with read_frame(frame.path) as rgb:
                if pixel_digest(rgb) != frame.pixel_sha256:
                    raise ValueError("Reference image changed during collection")
                for method in rng.sample(list(METHODS), len(METHODS)):
                    row, dets = _request(model, rgb, method, cuda)
                    row.update(cohort=name, image_id=frame.image_id, repeat=repeat,
                               counts=_counts(frame, dets))
                    by_method[method].append(row)
                    # Preserve compact full-frame predictions for local review
                    # without multiplying the transfer size by every repeat.
                    if repeat == 0:
                        row["detections_xyxy_score"] = [[*d.xyxy, d.score] for d in dets]
                    stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
        stream.flush()
    return dict(frames=len(frames), width=frames[0].width, height=frames[0].height,
                sources=[dict(image_id=f.image_id, pixel_sha256=f.pixel_sha256,
                              group_id=dict(f.groups)["group_id"]) for f in frames],
                methods={m: _summarize(rows, len(frames), repeats) for m, rows in by_method.items()})


def run(data, weights, output, device, warmup=10, repeats=5, quick=False):
    import torch

    if warmup < 1 or repeats < 1:
        raise ValueError("Warmup and repeats must be positive")
    if quick:
        warmup = repeats = 1
    cuda = torch.cuda if device == "cuda" else None
    if cuda is not None and (not cuda.is_available() or cuda.device_count() != 1):
        raise RuntimeError("Expose exactly one free GPU via CUDA_VISIBLE_DEVICES")
    protocol, digest, _ = locked()
    spec = protocol["diagnostic"]
    if _sha(weights) != spec["weights_sha256"]:
        raise ValueError("Unexpected RF-DETR Small COCO weights")
    output.mkdir(parents=True, exist_ok=False)
    model = load_model(device=device, weights=weights)
    adapter = model.adapter
    if ((adapter.backend, adapter.version, adapter.device, adapter.weights_sha256, adapter.max_detections)
            != (spec["detector"], spec["version"], device, spec["weights_sha256"], 300)):
        raise ValueError("Unexpected RF-DETR runtime or candidate limit")
    rows = output / "frames.jsonl"
    cohorts = {}
    rng = random.Random(SEED)
    with rows.open("x", encoding="utf-8") as stream:
        for name in COHORTS:
            frames = _frames(data, name, quick)
            print(f"reference {name} warmup {warmup} per method", flush=True)
            result = _measure(model, name, frames, warmup, repeats, stream, cuda, rng)
            result["annotations_sha256"] = _sha(data / name / "valid" / "_annotations.coco.json")
            cohorts[name] = result
    report = dict(schema=1, device=device, backend=adapter.backend, version=adapter.version,
                  weights_sha256=adapter.weights_sha256, dtype=adapter.dtype, runtime=adapter.runtime,
                  hardware=_hardware(), versions=_runtime(device), protocol_sha256=digest, quick=quick,
                  warmup=warmup, repeats=repeats, seed=SEED, score_exclusive=SCORE, iou=IOU,
                  max_per_input=adapter.max_detections, max_per_frame=LIMIT, methods=METHODS,
                  scope="Decoded RGB through synchronized merged top-500. First repeat for counts.",
                  requests=sum(c["frames"] for c in cohorts.values()) * repeats * len(METHODS),
                  cohorts=cohorts, frames_sha256=_sha(rows))
    with (output / "report.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "mps", "cpu"), default="cuda")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--quick", action="store_true", help="One warmup and measurement per method and size")
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    result = run(**vars(args))
    print(f"reference complete, {result['requests']} measured requests", flush=True)


if __name__ == "__main__":
    main()
