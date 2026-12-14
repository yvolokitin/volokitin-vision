"""Evaluate the spatial heads without access to validation data during proposal generation."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from itertools import islice
import json
import math
from pathlib import Path
import statistics
import time

import numpy as np
import torch

from volokitin_vision.datasets import load_dataset
from volokitin_vision.detectors import Detection
from volokitin_vision.evaluation import average_precision
from volokitin_vision.tiling import nms
from . import detail09, detail09_net as net, geometry10 as geo, pilot05, scale11, train14
from .rank10 import sha


def decode(raw, origins, indices, width, height, stride, anchor):
    """Use four-pixel displacement units even for the grid with two-pixel spacing."""
    m, side = net.HALO//stride, net.CORE//stride
    data = raw[:, :, m:-m, m:-m].flatten(2)
    if data.shape[2] != side*side:
        raise ValueError("Unexpected output size")
    cell = torch.arange(side*side, device=raw.device)
    extent = raw.new_tensor([[width-x, height-y] for x, y, _, _ in origins])
    valid = ((cell % side)*stride < extent[:, :1]) & ((cell // side)*stride < extent[:, 1:])
    scores, ids = data[:, 0].masked_fill(~valid, -torch.inf).topk(net.PER_TILE)
    geom = net.geometry(data[:, 1:].gather(2, ids.unsqueeze(1).expand(-1, 4, -1)))
    rows = torch.cat([ids[:, None].float(), scores[:, None].sigmoid(), geom], 1)
    for window, tile_id, entries in zip(origins, indices, rows.transpose(1, 2).cpu().tolist(), strict=True):
        x, y, x1, y1 = window
        observed = max(0, x-net.HALO), max(0, y-net.HALO), x1, y1
        for index, score, dx, dy, lw, lh in entries:
            if not all(map(math.isfinite, (score, dx, dy, lw, lh))):
                raise ValueError("Nonfinite output")
            if score <= 0:
                continue
            j, i = divmod(int(index), side)
            cx = x + stride*(i+.5) + 4*dx
            cy = y + stride*(j+.5) + 4*dy
            rx, ry = .5*anchor[0]*math.exp(lw), .5*anchor[1]*math.exp(lh)
            box = max(0., cx-rx), max(0., cy-ry), min(width, cx+rx), min(height, cy+ry)
            if box[0] < box[2] and box[1] < box[3]:
                yield Detection(1, "person", score, box, tile_id, observed)


def _fill(grid, origins, raw, stride, anchor, width, height):
    margin = net.HALO//stride
    side = net.CORE//stride
    geom = net.geometry(raw[:, 1:, margin:-margin, margin:-margin]).cpu().numpy().astype(np.float64)
    y, x = np.indices((side, side))
    for (u, v, _, _), (dx, dy, lw, lh) in zip(origins, geom, strict=True):
        i, j = u//stride, v//stride
        section = grid[j:j+side, i:i+side]
        centers = np.stack((u+stride*(x+.5)+4*dx, v+stride*(y+.5)+4*dy), axis=-1)
        sizes = np.stack((anchor[0]*np.exp(lw), anchor[1]*np.exp(lh)), axis=-1)
        boxes = geo.clipped(centers, sizes, (width, height))
        section[:] = boxes[:section.shape[0], :section.shape[1]]


@torch.inference_mode()
def infer(model, pixels, *, diagnostic=False, windows=None):
    """The diagnostic path retains dense decoded boxes and is excluded from timing."""
    if model.training or (diagnostic and windows is not None):
        raise ValueError("Expected eval mode and a full grid for diagnostics")
    h, w = pixels.shape[:2]
    stride = model.stride
    grid = None
    if diagnostic:
        grid = np.empty((math.ceil(h/stride), math.ceil(w/stride), 4), dtype=np.float64)
    candidates = []
    device = next(model.parameters()).device
    if windows is None:
        windows = ((i, origin, patch) for i, (origin, patch) in enumerate(net.patches(pixels)))
    windows = iter(windows)
    while part := list(islice(windows, 4)):
        indices, origins, images = zip(*part, strict=True)
        raw = model(torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).to(device))
        candidates.extend(decode(raw, origins, indices, w, h, stride, model.anchor))
        if diagnostic:
            _fill(grid, origins, raw, stride, model.anchor, w, h)
    kept = nms(candidates, .5)
    return grid, candidates, kept, kept[:net.MAX_BOXES]


def coverage(frame, output, reach, stride):
    grid, *stages = output
    if not np.isfinite(grid).all():
        raise ValueError("Nonfinite geometry")
    arrays = [np.asarray([d.xyxy for d in dets], dtype=np.float64).reshape(-1, 4) for dets in stages]
    hits = dict(pilot05.events(frame, stages[-1])["hits"])
    for ann, (_, box) in zip(frame.annotation_ids, frame.boxes, strict=True):
        l, t, r, b = box
        shifts = list(zip(geo.SHIFTS, geo.offsets(box, frame.width), strict=True)) if b-t < 12 else [(0, 0)]
        for shift, delta in shifts:
            target = l+delta, t, r+delta, b
            a = max(0, math.floor((target[0]-reach[0])/stride))
            c = math.ceil((target[2]+reach[0])/stride)
            top = max(0, math.floor((t-reach[1])/stride))
            bottom = math.ceil((b+reach[1])/stride)
            flags = [geo.covered(target, grid[top:bottom, a:c])]
            flags.extend(geo.covered(target, arr) for arr in arrays)
            if flags != sorted(flags, reverse=True) or (not shift and ann in hits and not flags[-1]):
                raise ValueError("Inconsistent coverage")
            yield dict(frame=frame.image_id, group=dict(frame.groups)["group_id"], annotation=ann,
                       height=b-t, area=(r-l)*(b-t), shift=shift, delta=delta,
                       **dict(zip(geo.STAGES[:4], flags, strict=True)), score=hits.get(ann) if not shift else None)


def summarize(frames, predicted, categories):
    rows = [pilot05.events(f, predicted[f.image_id]) for f in frames]
    threshold = pilot05.cutoff(rows, .5, floor=0.)
    groups = sorted({row["group"] for row in rows})
    result = {}
    for group in ["all", *groups]:
        subset = [r for r in rows if group == "all" or r["group"] == group]
        preds = {r["image_id"]: predicted[r["image_id"]] for r in subset}
        truth = {f.image_id: f.boxes for f in frames if f.image_id in preds}
        ap = average_precision(truth, preds, categories, max_detections=net.MAX_BOXES)
        short = [(i, dict(row["hits"]).get(i)) for row in subset for i, _, h in row["gt"] if h < 12]
        result[group] = dict(**ap, fixed=pilot05.counts(subset, .25),
                             matched=pilot05.counts(subset, threshold),
                             short_gt=len(short), short_hits=sum(s is not None for _, s in short),
                             short_fixed=sum(s is not None and s > .25 for _, s in short))
    return result


def collect(dataset, folder, dest):
    data = load_dataset(dataset, require_groups=True)
    if detail09._identity(data.valid) != geo.FRAMES or detail09._identity(data.train) != scale11.TRAIN:
        raise ValueError("Expected the locked UAVid split")
    model, spec = train14.restore(folder, data.train)
    dest.mkdir(parents=True, exist_ok=False)
    reach = 6 + .5*np.array(model.anchor)*math.exp(net.LIMIT)
    predicted, elapsed, checks = {}, [], []
    with (dest/"predictions.jsonl").open("x") as file:
        for i, frame in enumerate(data.valid):
            pixels = detail09._pixels(frame)
            if not i:
                infer(model, pixels)
            start = time.perf_counter()
            detections = infer(model, pixels)[-1]
            elapsed.append((time.perf_counter()-start)*1000)
            output = infer(model, pixels, diagnostic=True)
            if output[-1] != detections:
                raise ValueError("Diagnostic replay differs")
            checks.extend(coverage(frame, output, reach, model.stride))
            del output
            predicted[frame.image_id] = detections
            row = dict(image_id=frame.image_id, pixel_sha256=frame.pixel_sha256,
                       detections=[asdict(d) for d in detections])
            print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=file)
            print(i+1, frame.image_id, elapsed[-1], flush=True)
    geo.save(dest/"coverage.csv", checks)
    summary = summarize(data.valid, predicted, data.categories)
    info = {k: spec[k] for k in ("seed", "head", "context", "steps", "parameters", "batches_sha256",
                                "initial_sha256", "checkpoint_sha256", "train_sha256")}
    detail09._write(dest/"report.json", dict(**info, evaluation_sha256=geo.FRAMES, groups=summary,
                    stride=model.stride, latency_ms=elapsed, mean_ms=statistics.mean(elapsed),
                    files={name: sha(dest/name) for name in ("coverage.csv", "predictions.jsonl")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset", "model", "output"):
        parser.add_argument("--"+key, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    collect(args.dataset, args.model, args.output)
