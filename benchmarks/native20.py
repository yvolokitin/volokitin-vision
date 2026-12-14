"""Evaluate a restored Pilot 19 checkpoint in source pixels, including native 8K."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import statistics
import time

from volokitin_vision import load_model
from volokitin_vision.datasets.coco import _load_split
from . import detail09, transfer19, vision17


def evaluate(root, folder, domain, output, device):
    from volokitin_vision.detectors import spatial
    from . import full14
    fit = json.loads((folder/"report.json").read_bytes())
    detector = load_model("spatial", device=device, checkpoint=folder/"model.pt").adapter
    if detector.weights_sha256 != fit["checkpoint_sha256"] or detector.categories != transfer19.PERSON:
        raise ValueError("Invalid transfer checkpoint")
    if (fit["task"] not in ("uav", "sea") or domain not in (fit["task"], "native8")
            or (domain == "native8" and fit["frames"] not in (5, 50))):
        raise ValueError("Unplanned transfer comparison")
    cats, frames = _load_split(root/domain/"valid")
    if cats != transfer19.PERSON or len(frames) != {"uav": 32, "sea": 45, "native8": 4}[domain]:
        raise ValueError("Unexpected validation split")
    if domain == fit["task"]:
        train_groups = set(fit["groups"])
        if any(dict(f.groups)["group_id"] in train_groups for f in frames):
            raise ValueError("Validation group used for training")
    output.mkdir(parents=True, exist_ok=False)
    path = output/"predictions.jsonl"
    predicted, elapsed = {}, []
    with path.open("x") as stream:
        for i, frame in enumerate(frames):
            rgb = detail09._pixels(frame)
            if i == 0:
                spatial.detect(detector.model, rgb, cats)
            detector.synchronize()
            start = time.perf_counter()
            dets = spatial.detect(detector.model, rgb, cats)
            detector.synchronize()
            elapsed.append((time.perf_counter()-start)*1000)
            predicted[frame.image_id] = dets
            row = dict(image_id=frame.image_id, pixel_sha256=frame.pixel_sha256, ms=elapsed[-1],
                       width=frame.width, height=frame.height, detections=[asdict(d) for d in dets])
            print(json.dumps(row, separators=(",", ":"), allow_nan=False), file=stream)
            if (i+1) % 10 == 0:
                print(i+1, len(frames), flush=True)
    groups = full14.summarize(frames, predicted, cats)
    info = {k: fit[k] for k in ("checkpoint_sha256", "origin", "seed", "steps", "batch", "batches_sha256",
                                "task", "frames", "source_sha256", "image_ids", "parent_sha256")}
    result = dict(domain=domain, evaluation_sha256=detail09._identity(frames), device=detector.device,
                  groups=groups, predictions_sha256=spatial.digest(path), fit=info, mean_ms=statistics.mean(elapsed),
                  p50_ms=statistics.median(elapsed), p95_ms=sorted(elapsed)[math.ceil(.95*len(elapsed))-1]
                  if len(elapsed) >= 20 else None)
    vision17.write(output/"report.json", result)
    print(json.dumps(groups["all"], allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "folder", "output"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--domain", choices=("uav", "sea", "native8"), required=True)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    args = parser.parse_args()
    import torch
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    evaluate(**vars(args))
