"""Crops for training a standalone RGB refinement module on frozen Lab boxes."""

from __future__ import annotations

import argparse
import json
import time
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import data17, lab31
from . import rank32_cache as cache

HEIGHT = 32
WIDTH = 24
SCALES = (1.0, 2.5)


def _sample(pixels, grid):
    """Portable float32 bilinear RGB sampling with neutral gray outside the image."""
    h, w = pixels.shape[:2]
    lower = np.floor(grid)
    x, y = lower[..., 0].astype(np.int32), lower[..., 1].astype(np.int32)
    dx, dy = grid[..., 0] - lower[..., 0], grid[..., 1] - lower[..., 1]
    result = np.zeros((*x.shape, 3), np.float32)
    for xx, wx in ((x, 1 - dx), (x + 1, dx)):
        for yy, wy in ((y, 1 - dy), (y + 1, dy)):
            data = pixels[yy.clip(0, h - 1), xx.clip(0, w - 1)]
            data[(yy < 0) | (yy >= h) | (xx < 0) | (xx >= w)] = 128
            result += data * (wx * wy)[..., None]
    return np.rint(result).astype(np.uint8)


@lru_cache(maxsize=1)
def fast_cv2():
    """Use remap only when this build supports full-precision sampling."""
    try:
        import cv2
    except (ImportError, OSError):
        return None
    if cv2.__version__ != "5.1.0":
        return None
    # Older remap kernels rounded offsets to 1/32, altering RGB by several levels.
    rgb = np.broadcast_to(np.array([0, 255], np.uint8)[None, :, None], (2, 2, 3)).copy()
    grid = np.array([[[0.014, 0.1], [0.046, 0.6], [0.093, 0.7]]], np.float32)
    if np.array_equal(cv2.remap(rgb, grid, None, cv2.INTER_LINEAR), _sample(rgb, grid)):
        return cv2
    return None


def patches(pixels, proposals, *, local=False):
    """Sample square pixels at two radii without forcing a person into a fixed aspect."""
    cv2 = fast_cv2()

    if pixels.ndim != 3 or pixels.shape[2] != 3 or pixels.dtype != np.uint8:
        raise ValueError("Expected uint8 RGB")
    if not len(proposals):
        return np.empty((0, HEIGHT, WIDTH, 3 if local else 6), dtype=np.uint8)
    if len(proposals) > 500:
        raise ValueError("Expected capped proposals")
    boxes = np.asarray(proposals[:, :4], dtype=np.float32)
    wh = boxes[:, 2:] - boxes[:, :2]
    if not (np.isfinite(boxes).all() and (wh > 0).all()):
        raise ValueError("Invalid proposal")
    mid = (boxes[:, 2:] + boxes[:, :2]) * 0.5 - 0.5
    scale = np.maximum(1.6 * wh[:, 1], 1.75 * wh[:, 0]) / HEIGHT
    uv = np.arange(WIDTH, dtype=np.float32) + (0.5 - WIDTH * 0.5)
    vv = np.arange(HEIGHT, dtype=np.float32) + (0.5 - HEIGHT * 0.5)
    grid = np.empty((len(boxes), HEIGHT, WIDTH, 2), np.float32)
    result = []
    for factor in SCALES[:1] if local else SCALES:
        grid[..., 0] = (mid[:, 0:1] + factor * scale[:, None] * uv)[:, None, :]
        grid[..., 1] = (mid[:, 1:2] + factor * scale[:, None] * vv)[:, :, None]
        if cv2 is None or max(pixels.shape[:2]) >= 32767:
            image = _sample(pixels, grid)
        else:
            image = cv2.remap(
                pixels,
                grid.reshape(-1, WIDTH, 2),
                None,
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(128, 128, 128),
            )
        result.append(image.reshape(len(boxes), HEIGHT, WIDTH, 3))
    return np.concatenate(result, axis=-1)


def labels(frame, proposals):
    """Get full GT and single closest-overlap target per proposal. Ignore void regions."""
    boxes = proposals[:, :4]
    areas = (boxes[:, 2:] - boxes[:, :2]).prod(1)

    def intersection(gt):
        u = np.maximum(boxes[:, None, :2], gt[None, :, :2])
        v = np.minimum(boxes[:, None, 2:], gt[None, :, 2:])
        return (v - u).clip(min=0).prod(2)

    truth = np.array(
        [b for c, b in frame.boxes if c in (1, 2)], dtype=np.float32
    ).reshape(-1, 4)
    ignored = np.array(frame.ignored, dtype=np.float32).reshape(-1, 4)
    mx = np.zeros(len(boxes), dtype=np.float32)
    target = np.zeros_like(boxes)
    if len(truth):
        inter = intersection(truth)
        overlap = inter / (
            areas[:, None] + (truth[:, 2:] - truth[:, :2]).prod(1)[None, :] - inter
        )
        idx = overlap.argmax(1)
        mx = overlap[np.arange(len(boxes)), idx]
        target = truth[idx] - boxes
        target /= np.tile(boxes[:, 2:] - boxes[:, :2], (1, 2))
    ioa = intersection(ignored).max(axis=1, initial=0) / areas
    active = (ioa < 0.5) | (mx >= 0.25)
    return truth, active, np.column_stack((mx, target))


def subset(name, targets, active, fit):
    if not fit:
        return np.flatnonzero(active)
    # Keep all near misses, top 48 background scores and up to 32 other negatives per frame.
    neg = np.flatnonzero(active & (targets[:, 0] < 0.25))
    positive = np.flatnonzero(active & (targets[:, 0] >= 0.25))
    seed = int.from_bytes(sha256(("patch32:" + name).encode()).digest()[:8], "big")
    random = np.random.default_rng(seed)
    middle = random.choice(neg[48:], min(32, max(0, len(neg) - 48)), replace=False)
    return np.sort(np.concatenate([positive, neg[:48], middle]))


def prepare(vis, proposals, output, follow=False):
    if (cv2 := fast_cv2()) is not None:
        cv2.setNumThreads(1)
    start = time.perf_counter()
    frames = data17.read_split(vis, "train")
    hashes = {f.name: cache.digest(f.path) for f in frames}
    rows = [(f.name, hashes[f.name], f.rows) for f in frames]
    if (
        sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()
        != lab31.TRAIN_SHA256
    ):
        raise ValueError("Unexpected VisDrone train data")
    order = list(cache.partition(frames, hashes))
    manifest = proposals / "manifest.json"
    if not manifest.exists() and not follow:
        raise FileNotFoundError(manifest)
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for i, (frame, model, split) in enumerate(order):
        source = proposals / (frame.name + ".npy")
        if follow:
            end = time.time() + 180
            while not source.exists() and time.time() < end:
                time.sleep(0.8)
        detections = np.load(source, allow_pickle=False)
        pixels = cache.rgb(frame, hashes[frame.name])
        truth, active, y = labels(frame, detections)
        idx = subset(frame.name, y, active, split == "fit")
        crops = patches(pixels, detections[idx])
        target = output / (frame.name + ".npz")
        np.savez(
            target,
            patches=crops,
            proposals=detections[idx],
            labels=y[idx],
            truth=truth,
            size=np.array(pixels.shape[:2], np.int32),
        )
        records.append(
            {
                "name": frame.name,
                "proposals": cache.digest(source),
                "model": model,
                "split": split,
                "filename": target.name,
                "digest": cache.digest(target),
                "count": len(idx),
            }
        )
        if i in (0, 9) or (i + 1) % 100 == 0:
            print(i + 1, split, time.perf_counter() - start, flush=True)
            (output / "progress.json").write_text(json.dumps(records))
    if follow:
        deadline = time.time() + 30
        while not manifest.exists() and time.time() < deadline:
            time.sleep(0.5)
    check = json.loads(manifest.read_text())
    if (
        check["archive"] != cache.ARCHIVE
        or check["train"] != lab31.TRAIN_SHA256
        or len(check["rows"]) != len(records)
        or any(
            r[k] != a[k]
            for r, a in zip(records, check["rows"], strict=True)
            for k in ("name", "proposals", "model", "split")
        )
    ):
        raise ValueError("Proposal manifest mismatch")
    (output / "manifest.json").write_text(
        json.dumps({"source": cache.digest(manifest), "rows": records})
    )
    print(
        "completed",
        len(records),
        sum(r["count"] for r in records),
        time.perf_counter() - start,
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("vis", "proposals", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--follow", action="store_true")
    prepare(**vars(parser.parse_args()))
