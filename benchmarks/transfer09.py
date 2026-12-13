"""Private development controls for Pilot 09. Each train/evaluate call is a fresh process."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from time import monotonic

from volokitin_vision import load_model
from volokitin_vision.datasets import load_dataset
from volokitin_vision.evaluation import average_precision
from volokitin_vision.export import write_json
from .pilot05 import counts, cutoff, events
from .protocol import locked, top_k


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def train(adapter, args):
    """Keep weights and provenance only. Remove generated training tiles with the scratch tree."""
    with tempfile.TemporaryDirectory(dir=args.output) as scratch:
        run = adapter.train(args.dataset, args.epochs, Path(scratch) / "run", batch_size=4,
                            seed=args.seed, tile_size=1024, overlap=192, input_size=args.size,
                            lr=1e-4, require_groups=True)
        report = json.loads(run.report.read_bytes())
        if report["checkpoint_sha256"] != sha(run.checkpoint) or not report["steps"]:
            raise ValueError("Invalid training receipt")
        for path in (run.checkpoint, run.report, run.report.parent / "config.json",
                     run.report.parent / "tiles" / "manifest.json"):
            shutil.move(path, args.output / path.name)
    print(f"Trained {report['steps']} updates", flush=True)


def evaluate(model, args):
    data = load_dataset(args.dataset, require_groups=True)
    if [(c.category_id, c.name) for c in data.categories] != [(1, "person")]:
        raise ValueError("Expected person-only development data")
    truth = {f.image_id: f.boxes for f in data.valid}
    predicted, track = {}, []
    log = args.output / "predictions.jsonl"
    with log.open("x", encoding="utf-8") as file:
        for i, frame in enumerate(data.valid):
            result = model.predict(frame.path, classes=["person"], mode="tiled", tile_size=1024,
                                   overlap=192, input_size=args.size, score=0., iou=.5, batch_size=4)
            boxes = predicted[frame.image_id] = top_k(result.detections, 500)
            track.append(events(frame, boxes))
            row = dict(image_id=frame.image_id, pixel_sha256=frame.pixel_sha256,
                       detections=[asdict(d) for d in boxes], stats=result.stats)
            print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=file)
            if (i + 1) % 10 == 0:
                print(f"Evaluated {i + 1} of {len(data.valid)}", flush=True)
    metrics = average_precision(truth, predicted, data.categories, max_detections=500)
    metrics.update(fixed=counts(track, .25), matched=counts(track, cutoff(track, .5, floor=0.)))
    report = dict(metrics=metrics, device=args.device, input_size=args.size,
                  weights_sha256=model.adapter.weights_sha256, checkpoint=bool(args.checkpoint),
                  frames=len(data.valid), predictions_sha256=sha(log))
    write_json(args.output / "report.json", report)
    print("Fixed point", metrics["fixed"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "evaluate"))
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu", "mps"), default="cuda")
    parser.add_argument("--size", type=int, choices=(512, 768), required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=1)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--weights", type=Path)
    source.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    if args.action == "train" and (args.checkpoint or args.epochs < 1):
        parser.error("Training requires COCO weights and a positive epoch count")
    import torch

    if args.device == "cuda" and torch.cuda.device_count() != 1:
        raise ValueError("Require one visible CUDA device per process")
    torch.set_num_threads(2)
    start = monotonic()
    model = load_model(weights=args.weights, checkpoint=args.checkpoint, device=args.device)
    if args.weights and model.adapter.weights_sha256 != locked()[0]["diagnostic"]["weights_sha256"]:
        raise ValueError("Unexpected RF-DETR Small weights")
    if args.checkpoint and model.adapter.settings.get("input_size") != args.size:
        raise ValueError("Checkpoint and requested input resolution differ")
    args.output.mkdir(parents=True, exist_ok=False)
    (train if args.action == "train" else evaluate)(model, args)
    print(f"{args.action} complete in {monotonic()-start:.1f} s", flush=True)


if __name__ == "__main__":
    main()
