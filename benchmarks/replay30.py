"""Frozen-proposal counterpart to the live RF comparison. No timing claims."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np
import torch

from volokitin_vision import load_model
from volokitin_vision.datasets.coco import pixel_digest, read_frame
from volokitin_vision.tiling import nms
from . import baselines18, pilot30, routes30
from .transfer09 import sha
from .vision17 import write


def capture(root, weights, output, device):
    if sha(weights) != baselines18.WEIGHTS["rf"]:
        raise ValueError("Unexpected RF weights")
    model = load_model(weights=weights, device=device)
    if (model.adapter.max_detections != 300 or model.adapter.version != "1.13.2"
            or model.adapter.device != device):
        raise ValueError("Unexpected RF runtime")
    output.mkdir(parents=True, exist_ok=False)
    for domain in baselines18.COHORTS:
        data = baselines18.dataset(root, domain)
        with (output/f"{domain}-raw.jsonl").open("x") as out:
            for frame in data.valid:
                with read_frame(frame.path) as rgb:
                    if pixel_digest(rgb) != frame.pixel_sha256:
                        raise ValueError("Changed image")
                    preview = model.predict(rgb, mode="whole", input_size=640, score=0.)
                    grid = model.predict(rgb, mode="tiled", input_size=640, score=0., classes=["person"],
                                         tile_size=1024, overlap=192, batch_size=4)
                    if (grid.stats["retries"] or preview.stats["retries"]
                            or grid.stats["windows"] != routes30.windows(*rgb.size)):
                        raise ValueError("Changed capture geometry or execution")
                    row = dict(image_id=frame.image_id, pixel_sha256=frame.pixel_sha256,
                               rf=model.adapter.weights_sha256, batches=grid.stats["batch_sizes"],
                               overview=list(map(asdict, preview.detections)), local=list(map(asdict, grid.candidates)))
                    print(json.dumps(row, allow_nan=False), file=out, flush=True)


def validate(frame, row):
    regions = routes30.windows(frame.width, frame.height)
    if (row["image_id"] != frame.image_id or row["pixel_sha256"] != frame.pixel_sha256
            or row["rf"] != baselines18.WEIGHTS["rf"]
            or row["batches"] != [min(4, len(regions)-i) for i in range(0, len(regions), 4)]):
        raise ValueError("Unexpected frame, RF weights or batches")
    preview, candidates = ([baselines18._detection(t) for t in row[k]] for k in ("overview", "local"))
    for boxes, windows in ((preview, [(0, 0, frame.width, frame.height)]), (candidates, regions)):
        if max(Counter(d.tile_id for d in boxes).values(), default=0) > 300:
            raise ValueError("Unexpected input cap")
        for d in boxes:
            x, y, r, b = d.xyxy
            l, t, right, bottom = d.window
            if (type(d.tile_id) is not int or not 0 <= d.tile_id < len(windows)
                    or windows[d.tile_id] != d.window or not l <= x < r <= right
                    or not t <= y < b <= bottom or not 0 < d.score <= 1
                    or d.category_id not in routes30.CATEGORIES
                    or (boxes is candidates and (d.category_id, d.name) != (1, "person"))):
                raise ValueError("Invalid source candidate")
    if nms(preview, .5) != preview:
        raise ValueError("Expected NMS on the overview")
    return preview, candidates


def covered(truth, boxes):
    """Boolean per label. Unlike TP this permits shared evidence."""
    if not len(truth) or not boxes:
        return np.zeros(len(truth), dtype=bool)
    det = np.array([d.xyxy for d in boxes])
    lo = np.maximum(truth[:, None, :2], det[:, :2])
    hi = np.minimum(truth[:, None, 2:], det[:, 2:])
    intersection = np.prod(np.maximum(hi-lo, 0), axis=2)
    areas = np.prod(truth[:, 2:]-truth[:, :2], axis=1)
    union = areas[:, None] + np.prod(det[:, 2:]-det[:, :2], axis=1) - intersection
    return (intersection >= .5 * union).any(axis=1)


def diagnostic(frame, crops, preview, local, result):
    small = np.array([box for _, box in frame.boxes
                      if (box[2]-box[0])*(box[3]-box[1]) < 1024]).reshape(-1, 4)
    center = (small[:, :2]+small[:, 2:])/2
    inside = np.zeros(len(small), dtype=bool)
    for l, t, r, b in crops:
        inside |= ((center >= (l, t)) & (center < (r, b))).all(axis=1)
    before = covered(small, [d for d in preview if d.category_id == 1]) | covered(small, local)
    after = covered(small, result)
    return dict(small=len(small), centers=int(inside.sum()), before=int(before.sum()), after=int(after.sum()),
                lost=int((before & ~after).sum()), gained=int((after & ~before).sum()),
                inside_without_proposal=int((inside & ~before).sum()), inputs=1+len(crops))


def replay(data, path, output):
    predictions = {key: {} for key in ("preview", *routes30.ROUTES)}
    totals = {key: Counter() for key in predictions}
    with path.open() as stream, output.open("x") as file:
        for frame, row in zip(data.valid, map(json.loads, stream), strict=True):
            preview, candidates = validate(frame, row)
            with read_frame(frame.path) as image:
                if pixel_digest(image) != frame.pixel_sha256:
                    raise ValueError("Changed pixels")
                signal = routes30.signals(preview, image)
                regions = routes30.windows(*image.size)
            for key, predicted in predictions.items():
                selected = [] if key == "preview" else routes30.choose(
                    key, frame.width, frame.height, frame.image_id, signal)
                ids = {j: pos for pos, j in enumerate(selected, 1)}
                local = [replace(d, tile_id=ids[d.tile_id]) for d in candidates if d.tile_id in ids]
                result, joins = pilot30.merge(preview, local)
                predicted[frame.image_id] = result
                info = diagnostic(frame, [regions[i] for i in selected], preview, local, result)
                totals[key].update(info)
                record = dict(image_id=frame.image_id, method=key, chosen=selected, counts=info,
                              detections=list(map(asdict, result)), joins=joins)
                print(json.dumps(record, separators=(",", ":"), allow_nan=False), file=file)
    return dict(raw_sha256=sha(path), file_sha256=sha(output), counts=totals, methods={
        key: baselines18.summarize(data.valid, predicted, data.categories) for key, predicted in predictions.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--weights", type=Path, help="Record a fresh complete candidate cache")
    mode.add_argument("--cache", type=Path, help="Replay a previously recorded cache")
    parser.add_argument("--device", default="mps", choices=("mps", "cuda", "cpu"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.weights:
        capture(args.root, args.weights, args.output, args.device)
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        for domain in baselines18.COHORTS:
            result = replay(baselines18.dataset(args.root, domain), args.cache/f"{domain}-raw.jsonl",
                            args.output/f"{domain}.jsonl")
            write(args.output/f"{domain}.json", result)
            print(domain, result["file_sha256"], flush=True)


if __name__ == "__main__":
    main()
