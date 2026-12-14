"""Train or reload VV Spatial on original VisDrone DET splits.

All classes retain their official IDs. Training never opens the validation split.
The source is shared by the CPU development runs and the offline CUDA kit.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import random
import statistics
import time

import numpy as np
from PIL import Image

from . import data17, vismetric17
from volokitin_vision.detectors import Category

CATEGORIES = tuple(Category(i+1, name, i) for i, name in enumerate(vismetric17.CLASSES))


def write(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


def identity(frames):
    """Include original raw rows in annotation order and the actual JPEG bytes."""
    records = {}
    for frame in frames:
        with frame.path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        records[frame.name] = (digest, frame.rows)
    return (hashlib.sha256(json.dumps(records, separators=(",", ":")).encode()).hexdigest(),
            {name: item[0] for name, item in records.items()})


def pixels(frame, hashes):
    raw = frame.path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != hashes[frame.name]:
        raise ValueError(f"Image changed: {frame.name}")
    with Image.open(BytesIO(raw)) as image:
        return np.array(image.convert("RGB"))


def schedule(frames, seed, steps, batch):
    """Fixed order independent of the model, with four views per decoded frame."""
    if steps < 1 or batch < 4 or batch % 4 or not frames:
        raise ValueError("Expected frames, positive steps and a multiple of four crops")
    order, aug = random.Random(seed), random.Random(seed+1700)
    pool = []
    for _ in range(steps):
        group = []
        for _ in range(batch//4):
            if not pool:
                pool = list(range(len(frames)))
                order.shuffle(pool)
            group.append((pool.pop(), aug.getrandbits(63)))
        yield group


def prepare(frame, image, seed):
    from volokitin_vision.detectors.spatial import crop
    boxes = tuple((cid-1, rect) for cid, rect in frame.boxes)
    rng = random.Random(seed)
    return [crop(image, boxes, frame.ignored, rng, len(CATEGORIES), positive=i < 3)
            for i in range(4)]


def train(root, output, device, mode, seed, steps, batch):
    import torch
    from volokitin_vision.detectors import spatial

    frames = data17.read_split(root, "train")
    fingerprint, hashes = identity(frames)
    model = spatial.initialize(CATEGORIES, seed, mode).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    history, seen = [], Counter()
    batches = hashlib.sha256()
    output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    for step, group in enumerate(schedule(frames, seed, steps, batch)):
        samples = []
        for idx, aug in group:
            frame = frames[idx]
            seen[frame.name] += 1
            samples.extend(prepare(frame, pixels(frame, hashes), aug))
        for rgb, target in samples:
            batches.update(np.ascontiguousarray(rgb))
            batches.update(target)
        lr = .002*(.1+.9*.5*(1+math.cos(math.pi*step/steps)))
        value = spatial.update(model, optimizer, samples, lr)
        if step == 0 or (step+1) % 100 == 0 or step+1 == steps:
            history.append(dict(step=step+1, loss=value, lr=lr, seconds=time.perf_counter()-start))
            print(json.dumps(history[-1], allow_nan=False), flush=True)
    checkpoint = output/"model.pt"
    spatial.save(checkpoint, model, CATEGORIES)
    metadata = dict(checkpoint_sha256=spatial.digest(checkpoint), mode=mode, seed=seed, steps=steps,
                    batch=batch, device=device, frames=len(frames), seen=len(seen), visits=sum(seen.values()),
                    parameters=sum(p.numel() for p in model.parameters()), torch=str(torch.__version__),
                    train_sha256=fingerprint, batches_sha256=batches.hexdigest(), history=history,
                    loss_final=history[-1]["loss"], seconds=time.perf_counter()-start)
    write(output/"report.json", metadata)


def rows(dets):
    return [[x, y, r-x, b-y, d.score, d.category_id, -1, -1]
            for d in dets for x, y, r, b in [d.xyxy]]


def evaluate(root, output, device, checkpoint):
    import torch
    from volokitin_vision.detectors import spatial

    spec = json.loads((checkpoint.parent/"report.json").read_bytes())
    adapter = spatial.Detector(checkpoint, device)
    if (adapter.categories != CATEGORIES or spec["checkpoint_sha256"] != adapter.weights_sha256
            or adapter.model.mode != spec["mode"]):
        raise ValueError("Wrong detector or training record")
    frames = data17.read_split(root, "val")
    fingerprint, hashes = identity(frames)
    predictions, sizes, times = {}, {}, []
    output.mkdir(parents=True, exist_ok=False)
    path = output/"predictions.jsonl"
    with path.open("x") as stream:
        for i, frame in enumerate(frames):
            rgb = pixels(frame, hashes)
            h, w = rgb.shape[:2]
            sizes[frame.name] = (w, h)
            if not i:
                spatial.detect(adapter.model, rgb, CATEGORIES)
            adapter.synchronize()
            start = time.perf_counter()
            dets = spatial.detect(adapter.model, rgb, CATEGORIES)
            adapter.synchronize()
            elapsed = (time.perf_counter()-start)*1000
            times.append(elapsed)
            pred = rows(dets)
            predictions[frame.name] = pred
            row = dict(name=frame.name, width=w, height=h, sha256=hashes[frame.name], detections=pred, ms=elapsed)
            print(json.dumps(row, separators=(",", ":"), allow_nan=False), file=stream)
            if (i+1) % 25 == 0 or i+1 == len(frames):
                print(i+1, len(frames), flush=True)
    metrics = vismetric17.score({f.name: f.rows for f in frames}, predictions, image_sizes=sizes)
    report = dict(checkpoint_sha256=adapter.weights_sha256, mode=spec["mode"], seed=spec["seed"],
                  predictions_sha256=spatial.digest(path), evaluation_sha256=fingerprint,
                  device=device, frames=len(frames), torch=str(torch.__version__),
                  mean_ms=statistics.mean(times), p50_ms=statistics.median(times),
                  p95_ms=sorted(times)[math.ceil(len(times)*.95)-1] if len(times) >= 20 else None,
                  metrics=metrics)
    write(output/"report.json", report)
    print(json.dumps(metrics, allow_nan=False), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for name in ("train", "evaluate"):
        cmd = actions.add_parser(name)
        cmd.add_argument("--root", type=Path, required=True)
        cmd.add_argument("--output", type=Path, required=True)
        cmd.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
        if name == "train":
            cmd.add_argument("--mode", choices=("appearance", "detail"), required=True)
            cmd.add_argument("--seed", type=int, required=True)
            cmd.add_argument("--steps", type=int, default=6471)
            cmd.add_argument("--batch", type=int, default=8)
        else:
            cmd.add_argument("--checkpoint", type=Path, required=True)
    args = vars(parser.parse_args(argv))
    import torch
    from volokitin_vision.detectors.device import resolve_device
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    args["device"] = resolve_device(args["device"])
    action = args.pop("action")
    (train if action == "train" else evaluate)(**args)


if __name__ == "__main__":
    main()
