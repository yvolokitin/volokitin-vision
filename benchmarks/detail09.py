"""Paired stride-4 development experiment. No validation labels guide the detector.

python -m benchmarks.detail09 --dataset DATA --variant detail --steps 500 --overfit --output GATE
python -m benchmarks.detail09 --dataset DATA --reload GATE/model.pt --output REPLAY
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import torch

from volokitin_vision.datasets import load_dataset
from volokitin_vision.datasets.coco import pixel_digest, read_frame
from volokitin_vision.evaluation import average_precision

from .detail09_net import (
    ANCHOR, CORE, HALO, MAX_BOXES, PER_TILE, STRIDE, CenterNet09, encode, objective, predict, training_anchor,
)
from .pilot05 import counts, cutoff, events

SIDE = 160
BATCH = 6
FORMAT = "vv-detail09/1"


def _identity(frames):
    rows = [(f.image_id, f.pixel_sha256, f.groups, f.annotation_ids, f.boxes) for f in frames]
    return hashlib.sha256(json.dumps(rows, allow_nan=False).encode()).hexdigest()


def _pixels(frame):
    with read_frame(frame.path) as rgb:
        if pixel_digest(rgb) != frame.pixel_sha256:
            raise ValueError(f"Image changed after validation: {frame.path}")
        return np.array(rgb)


def _crop(pixels, boxes, rng, positive, overfit, anchor=ANCHOR):
    """Fixed sample policy independent of model, validation imagery or detections."""
    height, width = pixels.shape[:2]
    if positive:
        left, top, right, bottom = rng.choice(boxes)
        x = int((left+right)/2) - rng.randrange(HALO+8, SIDE-HALO-8)
        y = int((top+bottom)/2) - rng.randrange(HALO+8, SIDE-HALO-8)
    else:
        x = rng.randrange(width) - SIDE//2
        y = rng.randrange(height) - SIDE//2
    # In the gate keep the phase of the full-frame stride exactly.
    if overfit:
        x, y = x // STRIDE * STRIDE, y // STRIDE * STRIDE
    l, t, r, b = max(0, x), max(0, y), min(width, x+SIDE), min(height, y+SIDE)
    sample = np.full((SIDE, SIDE, 3), 128, dtype=np.uint8)
    sample[t-y:b-y, l-x:r-x] = pixels[t:b, l:r]
    local = [(l-x, t-y, r-x, b-y) for l, t, r, b in boxes]
    if not overfit and rng.random() < .5:
        sample = sample[:, ::-1]
        local = [(SIDE-r, t, SIDE-l, b) for l, t, r, b in local]
    return sample, encode(local, SIDE, anchor)


def _synchronize(device):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def fit(model, frames, options, device):
    positives = [i for i, frame in enumerate(frames) if frame.boxes]
    if not positives:
        raise ValueError("No person annotations in training frames")
    loaded = [(_pixels(frame), [box for _, box in frame.boxes]) for frame in frames]
    rng = random.Random(options["seed"])
    steps = options["steps"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    history = []
    start = perf_counter()
    for step in range(steps):
        batch = []
        for i in range(BATCH):
            positive = i % 2 == 0
            idx = rng.choice(positives) if positive else rng.randrange(len(frames))
            batch.append(_crop(*loaded[idx], rng, positive, options["overfit"], model.anchor))
        images, targets = zip(*batch)
        rgb = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).to(device)
        truth = torch.from_numpy(np.stack(targets)).to(device)
        lr = .002 * (.1 + .9 * .5 * (1 + math.cos(math.pi * step / steps)))
        optimizer.param_groups[0]["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        loss = objective(model(rgb), truth)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        optimizer.step()
        if step == 0 or (step+1) % 100 == 0 or step+1 == steps:
            _synchronize(device)
            value = loss.item()
            if not math.isfinite(value):
                raise ValueError("Non-finite training loss")
            row = dict(step=step+1, loss=value, seconds=perf_counter()-start, learning_rate=lr)
            history.append(row)
            print(json.dumps(row), flush=True)
    return history


def _write(path, obj):
    with path.open("x", encoding="utf-8") as file:
        json.dump(obj, file, indent=2, allow_nan=False)
        file.write("\n")


def restore(path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["format"] != FORMAT:
        raise ValueError("Unknown detail checkpoint")
    model = CenterNet09(payload["options"]["variant"], payload["options"].get("anchor", ANCHOR))
    model.load_state_dict(payload["weights"], strict=True)
    return model.eval(), payload["options"]


def evaluate(model, frames, categories, output):
    predicted, timings = {}, []
    with (output / "predictions.jsonl").open("x", encoding="utf-8") as file:
        for frame in frames:
            pixels = _pixels(frame)
            start = perf_counter()
            detections = predict(model, pixels)
            timings.append(perf_counter()-start)
            predicted[frame.image_id] = detections
            row = dict(image_id=frame.image_id, pixel_sha256=frame.pixel_sha256,
                       detections=[asdict(d) for d in detections])
            print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=file)
    truth = {f.image_id: f.boxes for f in frames}
    rows = [events(f, predicted[f.image_id]) for f in frames]
    ap = average_precision(truth, predicted, categories, max_detections=MAX_BOXES)
    return dict(**ap, fixed=counts(rows, .25), matched=counts(rows, cutoff(rows, .5, floor=0.)),
                all_candidates=counts(rows, 0.)), timings


def run(args):
    torch.manual_seed(args.seed)
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    dataset = load_dataset(args.dataset, require_groups=True)
    if [(c.category_id, c.name) for c in dataset.categories] != [(1, "person")]:
        raise ValueError("This probe requires only person, COCO ID 1")
    if args.reload:
        model, options = restore(args.reload)
    else:
        options = dict(steps=args.steps, seed=args.seed, variant=args.variant, overfit=args.overfit)
    train = dataset.train
    if options["overfit"]:
        examples = [f for f in train if f.boxes]
        if not examples:
            raise ValueError("Overfit requires a positive training image")
        train = (min(examples, key=lambda f: f.image_id),)
    if not args.reload:
        options["anchor"] = training_anchor(train)
        model = CenterNet09(args.variant, options["anchor"])
    signature = _identity(train)
    if args.reload and options["train_sha256"] != signature:
        raise ValueError("Original training data mismatch")
    options["train_sha256"] = signature
    frames = train if options["overfit"] else dataset.valid
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    model = model.to(args.device)
    checkpoint = args.reload
    history = []
    if not args.reload:
        history = fit(model, train, options, args.device)
        checkpoint = output / "model.pt"
        torch.save(dict(format=FORMAT, options=options, weights=model.cpu().state_dict()), checkpoint)
        model, _ = restore(checkpoint)
        model = model.to(args.device)
    metrics, timings = evaluate(model, frames, dataset.categories, output)
    peak = torch.cuda.max_memory_allocated() if args.device == "cuda" else None
    gate_passed = metrics["fixed"]["tp"] > 0 if options["overfit"] else None
    report = dict(**options, format=FORMAT, reloaded=bool(args.reload), metrics=metrics,
                  checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                  history=history, torch=str(torch.__version__), device=args.device,
                  gpu_peak_bytes=peak, parameters=sum(p.numel() for p in model.parameters()),
                  train_frames=len(train), evaluation_sha256=_identity(frames),
                  split="train" if options["overfit"] else "valid", gate_passed=gate_passed,
                  stride=STRIDE, crop_size=SIDE, batch=BATCH, halo=HALO,
                  tile_core=CORE, candidates_per_tile=PER_TILE,
                  decoded_frame_seconds=timings)
    _write(output / "report.json", report)
    print(json.dumps(dict(metrics=metrics, gate_passed=gate_passed)), flush=True)
    return 2 if gate_passed is False else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    parser.add_argument("--variant", choices=["base", "detail"], default="detail")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overfit", action="store_true")
    parser.add_argument("--reload", type=Path, help="Reuse saved training settings and weights")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
