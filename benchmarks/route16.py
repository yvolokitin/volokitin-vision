"""Evaluate content-based block selection with costs charged on every frame."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import random
import statistics
import time

import numpy as np
import torch

from volokitin_vision.datasets import load_dataset
from . import detail09, detail09_net as net, full14, geometry10 as geo, scale11, train14
from .rank10 import sha

METHODS = ("full", "uniform", "content")
PENALTY = 10.


def positions(width, height):
    return [(x, y) for y in range(0, height, net.CORE) for x in range(0, width, net.CORE)]


def features(pixels):
    """Sample local contrast, gradients and color every eight source pixels."""
    rows = []
    step = net.CORE
    for x, y in positions(pixels.shape[1], pixels.shape[0]):
        patch = pixels[y:y+step:8, x:x+step:8].astype(np.float32)/255
        grey = patch.mean(2)
        gx = np.abs(np.diff(grey, axis=1, prepend=grey[:, :1]))
        gy = np.abs(np.diff(grey, axis=0, prepend=grey[:1]))
        texture = np.maximum(gx, gy)
        rows.append([*patch.mean((0, 1)), *patch.std((0, 1)), gx.mean(), gy.mean(),
                     texture.std(), (texture > .1).mean(), (texture > .25).mean(),
                     (grey < .2).mean(), (grey > .8).mean()])
    return np.asarray(rows, dtype=np.float64)


def labels(frame):
    n = len(positions(frame.width, frame.height))
    cols = math.ceil(frame.width/net.CORE)
    row = np.zeros(n, dtype=int)
    for _, (l, t, r, b) in frame.boxes:
        if (r-l)*(b-t) < 1024:
            i, j = int((l+r)*.5/net.CORE), int((t+b)*.5/net.CORE)
            row[j*cols+i] += 1
    return row


def fit(frames):
    x = np.concatenate([features(detail09._pixels(f)) for f in frames])
    y = np.log1p(np.concatenate([labels(f) for f in frames]))
    mu = x.mean(0)
    std = np.maximum(x.std(0), .00001)
    z = (x - mu)/std
    w = np.linalg.solve(z.T @ z + PENALTY*np.eye(z.shape[1]), z.T @ (y-y.mean()))
    return dict(mean=mu.tolist(), std=std.tolist(), weights=w.tolist(), penalty=PENALTY)


def select(pixels, method, params):
    n = len(positions(pixels.shape[1], pixels.shape[0]))
    k = math.ceil(n/4)
    if method == "full":
        return list(range(n))
    if method == "uniform":
        return [math.floor((i+.5)*n/k) for i in range(k)]
    if method != "content":
        raise ValueError("Invalid selector")
    scores = (features(pixels)-params["mean"])/params["std"] @ params["weights"]
    return sorted(np.argsort(-scores, kind="stable")[:k].tolist())


def windows(pixels, chosen):
    """Build context only for selected blocks. Preserve full-grid tile IDs."""
    h, w = pixels.shape[:2]
    all_xy = positions(w, h)
    m, core = net.HALO, net.CORE
    for idx in chosen:
        x, y = all_xy[idx]
        left, top = max(x-m, 0), max(y-m, 0)
        right, bottom = min(x+core+m, w), min(y+core+m, h)
        a, b = left-x+m, top-y+m
        patch = np.full((core+2*m, core+2*m, 3), 128, np.uint8)
        patch[b:b+bottom-top, a:a+right-left] = pixels[top:bottom, left:right]
        yield idx, (x, y, right, bottom), patch


def request(model, pixels, method, params):
    start = time.perf_counter()
    chosen = select(pixels, method, params)
    output = full14.infer(model, pixels, windows=windows(pixels, chosen))[-1]
    return output, chosen, 1000*(time.perf_counter()-start)


def collect(model, data, params, folder, seed):
    rng = random.Random(1600+seed)
    tracks = {name: {} for name in METHODS}
    timings = {name: [] for name in METHODS}
    hits = dict.fromkeys(METHODS, 0)
    ceiling = 0
    with (folder/"frames.jsonl").open("x") as stream:
        for i, frame in enumerate(data.valid):
            pixels = detail09._pixels(frame)
            if i == 0:
                for method in METHODS:
                    request(model, pixels, method, params)
            results = {}
            for method in rng.sample(METHODS, len(METHODS)):
                dets, chosen, ms = request(model, pixels, method, params)
                tracks[method][frame.image_id] = dets
                timings[method].append(ms)
                results[method] = dict(ms=ms, blocks=chosen, detections=[asdict(d) for d in dets])
            counts = labels(frame)
            ceiling += int(sum(sorted(counts, reverse=True)[:math.ceil(len(counts)/4)]))
            for method in METHODS:
                hits[method] += int(counts[results[method]["blocks"]].sum())
            row = dict(image_id=frame.image_id, pixel_sha256=frame.pixel_sha256, results=results)
            print(json.dumps(row, separators=(",", ":"), allow_nan=False), file=stream)
            print(seed, i+1, flush=True)
    by_method = {}
    for method, preds in tracks.items():
        by_method[method] = dict(groups=full14.summarize(data.valid, preds, data.categories),
                                 centers=hits[method], mean_ms=statistics.mean(timings[method]),
                                 p95_ms=sorted(timings[method])[math.ceil(.95*len(data.valid))-1])
    return dict(methods=by_method, oracle_centers=ceiling, frames_sha256=sha(folder/"frames.jsonl"))


def decide(reports):
    if set(reports) != set(scale11.SEEDS):
        raise ValueError("Incomplete seed coverage")

    def metric(method, *fields):
        def read(row):
            value = row["methods"][method]
            for field in fields:
                value = value[field]
            return value
        return statistics.mean(read(row) for row in reports.values())

    def keep(*fields, ratio=1.):
        return metric("content", *fields) >= ratio*metric("full", *fields)

    checks = {g: keep("groups", g, "ap_small") for g in ("uav-lakeside", "uav-residential")}
    checks["budget"] = (metric("full", "groups", "all", "matched", "small_tp") > 0
                        and keep("groups", "all", "matched", "small_tp", ratio=.95))
    checks["latency"] = metric("content", "p95_ms") < metric("full", "p95_ms")
    return dict(checks=checks, passed=all(checks.values()))


def run(dataset, prefix, output):
    data = load_dataset(dataset, require_groups=True)
    if detail09._identity(data.valid) != geo.FRAMES or detail09._identity(data.train) != scale11.TRAIN:
        raise ValueError("Expected locked UAVid frames")
    params = fit(data.train)
    output.mkdir(parents=True, exist_ok=False)
    detail09._write(output/"selector.json", params)
    results = {}
    for seed in scale11.SEEDS:
        model, spec = train14.restore(Path(f"{prefix}-{seed}"), data.train)
        if spec["seed"] != seed or spec["steps"] != 3000:
            raise ValueError("Unexpected checkpoint")
        folder = output/str(seed)
        folder.mkdir()
        report = collect(model, data, params, folder, seed)
        report.update(seed=seed, model_sha256=spec["checkpoint_sha256"], evaluation_sha256=geo.FRAMES,
                      train_sha256=spec["train_sha256"], selector_sha256=sha(output/"selector.json"))
        results[seed] = report
        detail09._write(folder/"report.json", report)
    detail09._write(output/"decision.json", decide(results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset", "prefix", "output"):
        parser.add_argument("--"+key, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    run(args.dataset, args.prefix, args.output)
