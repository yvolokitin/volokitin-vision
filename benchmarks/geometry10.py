"""Frozen Pilot 09 geometry and matched horizontal controls, on CPU.

python -m benchmarks.geometry10 --pilot09 RUN_ROOT --output NEW_DIRECTORY
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import hashlib
from itertools import islice
import json
import math
from pathlib import Path

import numpy as np

MODEL = "82ecd75c8e79d6a89c07e4830dd8f6b4264a220d965cefde4aa4d05603ce87e3"
FRAMES = "a78e65478469fa6e3ef404f3fe585de6f69d277aee15a6e1127faf8894e3593e"
PREDICTIONS = "6e693e82f30913b507bc6c83187c0a4742dc9995026439e937d97d9274f1151f"
STRIDE = 4
SHIFTS = (0, *(sign*(120+112*k) for k in range(16) for sign in (-1, 1)))
STAGES = ("dense", "top100_tile", "nms", "top500_frame", "above_025")
EXPECTED = (237, 102, 93, 66, 42)


def offsets(box, width):
    """Wrap in the set of whole boxes with the same subcell phase, never clip GT."""
    l, _, r, _ = box
    if not 0 <= l < r <= width:
        raise ValueError("Invalid horizontal extent")
    left = math.floor(l / STRIDE)
    right = math.floor((width-r) / STRIDE)
    values = tuple(STRIDE*((left+s//STRIDE) % (left+right+1)-left) for s in SHIFTS)
    if len(set(values)) != len(SHIFTS):
        raise ValueError("Not enough distinct control positions")
    return values


def clipped(centers, sizes, extent):
    """Return xyxy for valid cells, including the same clipping as the detector."""
    half = .5*sizes
    return np.concatenate([np.maximum(centers-half, 0), np.minimum(centers+half, extent)], axis=-1)


def covered(box, candidates):
    """Nonexclusive IoU >= 0.5. Empty and invalid decoded boxes contribute no hits."""
    a, b, c, d = candidates.reshape(-1, 4).T
    l, t, r, bottom = box
    overlap = (a < r) & (b < bottom) & (c > l) & (d > t)
    a, b, c, d = a[overlap], b[overlap], c[overlap], d[overlap]
    w = np.minimum(c, r)-np.maximum(a, l)
    h = np.minimum(d, bottom)-np.maximum(b, t)
    union = (c-a)*(d-b)+(r-l)*(bottom-t)-w*h
    return int(np.any((w > 0) & (h > 0) & (w*h >= .5*union)))


def nearby(grid, box, reach):
    """Conservative bounds on all source cells whose predictions could overlap GT."""
    l, t, r, b = box
    x, y = reach
    return grid[max(0, math.floor((t-y)/STRIDE)):math.ceil((b+y)/STRIDE),
                max(0, math.floor((l-x)/STRIDE)):math.ceil((r+x)/STRIDE)]


def diagnose(grid, box, extent):
    """Repair one variable at a time in the 3x3 surrounding the intended cell."""
    l, t, r, b = box
    center = np.array([(l+r)*.5, (t+b)*.5])
    size = np.array([r-l, b-t])
    i, j = np.floor(center/STRIDE).astype(int)
    patch = grid[max(0, j-1):j+2, max(0, i-1):i+2].reshape(-1, 4)
    center_hit = covered(box, clipped(center, patch[:, 2:], extent))
    size_hit = covered(box, clipped(patch[:, :2], size, extent))
    label = ("neither", "center_only", "size_only", "either")[center_hit+2*size_hit]
    dx, dy = grid[j, i, :2]-center
    rw, rh = grid[j, i, 2:]/size
    band = "lt12" if size[1] < 12 else ("12to20" if size[1] < 20 else "ge20")
    return dict(width=size[0], height=size[1], band=band, repair=label,
                dx=dx, dy=dy, width_ratio=rw, height_ratio=rh)


def infer(model, pixels):
    """One full native pass. Ground truth is deliberately absent from this API."""
    import torch

    from . import detail09_net as net

    if model.training or net.STRIDE != STRIDE or (net.PER_TILE, net.MAX_BOXES) != (100, 500):
        raise ValueError("Model or candidate policy changed")
    height, width = pixels.shape[:2]
    side, margin = net.CORE//STRIDE, net.HALO//STRIDE
    rows, cols = math.ceil(height/STRIDE), math.ceil(width/STRIDE)
    grid = np.empty((rows, cols, 4), dtype=np.float64)
    y, x = np.indices((side, side))
    candidates = []
    windows = net.patches(pixels)
    begin = 0
    while part := list(islice(windows, 4)):
        origins, images = zip(*part, strict=True)
        raw = model(torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2))
        candidates.extend(net._decode(raw, origins, begin, width, height, model.anchor))
        begin += len(part)
        geom = net.geometry(raw[:, 1:, margin:-margin, margin:-margin]).numpy().astype(np.float64)
        for (u, v, _, _), (dx, dy, lw, lh) in zip(origins, geom, strict=True):
            i, j = u//STRIDE, v//STRIDE
            section = grid[j:j+side, i:i+side]
            values = np.stack((u+STRIDE*(x+.5+dx), v+STRIDE*(y+.5+dy),
                               model.anchor[0]*np.exp(lw), model.anchor[1]*np.exp(lh)), axis=-1)
            section[:] = values[:section.shape[0], :section.shape[1]]
    if not np.isfinite(grid).all():
        raise ValueError("Invalid geometry")
    kept = net.nms(candidates, .5)
    final = kept[:net.MAX_BOXES]
    stages = (candidates, kept, final, [d for d in final if d.score > .25])
    arrays = [np.asarray([d.xyxy for d in ds], dtype=np.float64).reshape(-1, 4) for ds in stages]
    # geometry() bounds the center drift by 1.5 cells and each log-size by LIMIT.
    reach = STRIDE*1.5 + .5*np.array(model.anchor)*math.exp(net.LIMIT)
    return grid, reach, arrays, final


def measure(frame, pixels, inference, reference):
    grid, reach, arrays, final = inference
    if json.loads(json.dumps([asdict(d) for d in final])) != reference["detections"]:
        raise ValueError("Frozen Pilot 09 detections changed")
    extent = pixels.shape[1], pixels.shape[0]
    dense = clipped(grid[:, :, :2], grid[:, :, 2:], extent)
    checks, misses = [], []
    for ann, (_, box) in zip(frame.annotation_ids, frame.boxes, strict=True):
        key = dict(frame=frame.image_id, group=dict(frame.groups)["group_id"], annotation=ann)
        l, t, r, b = box
        for s, dx in zip(SHIFTS, offsets(box, extent[0]), strict=True):
            target = l+dx, t, r+dx, b
            flags = [covered(target, nearby(dense, target, reach))]
            flags.extend(covered(target, arr) for arr in arrays)
            if flags != sorted(flags, reverse=True):
                raise ValueError("Coverage increased after filtering")
            checks.append(dict(**key, shift=s, dx=dx, **dict(zip(STAGES, flags, strict=True))))
            if not s and not flags[0]:
                misses.append(dict(**key, **diagnose(grid, box, extent)))
    return checks, misses


def save(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def run(root, out):
    import torch

    from volokitin_vision.datasets.coco import _load_split
    from . import detail09

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    folder = root/"detail/detail-42"
    checkpoint = folder/"model.pt"
    previous = (folder/"predictions.jsonl").read_bytes()
    if (hashlib.sha256(checkpoint.read_bytes()).hexdigest() != MODEL
            or hashlib.sha256(previous).hexdigest() != PREDICTIONS):
        raise ValueError("Frozen checkpoint or prediction SHA-256 mismatch")
    model, _ = detail09.restore(checkpoint)
    reference = {r["image_id"]: r for r in map(json.loads, previous.splitlines())}
    _, frames = _load_split(root/"data/uav/valid")
    if len(frames) != 32 or detail09._identity(frames) != FRAMES:
        raise ValueError("Frozen validation SHA-256 mismatch")
    out.mkdir(parents=True, exist_ok=False)
    checks, misses = [], []
    with torch.inference_mode():
        for i, frame in enumerate(frames, 1):
            pixels = detail09._pixels(frame)
            inference = infer(model, pixels)
            records, errors = measure(frame, pixels, inference, reference[frame.image_id])
            checks.extend(records)
            misses.extend(errors)
            print(f"Frames {i}/{len(frames)}", flush=True)
    totals = []
    for group in ["all", *sorted({r["group"] for r in checks})]:
        rows = [r for r in checks if group in ("all", r["group"])]
        for s in SHIFTS:
            sample = [r for r in rows if r["shift"] == s]
            counts = {k: sum(r[k] for r in sample) for k in STAGES}
            totals.append(dict(group=group, shift=s, gt=len(sample), **counts))
            if not s:
                print(group, len(sample), counts, flush=True)
                if group == "all" and (len(sample) != 407 or tuple(counts.values()) != EXPECTED):
                    raise ValueError("Pilot 09 unshifted counts changed")
    save(out/"by-gt.csv", checks)
    save(out/"misses.csv", misses)
    save(out/"totals.csv", totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot09", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.pilot09, args.output)
