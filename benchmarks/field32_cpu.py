"""Reproduce the VV Field R50 CPU timing trial on 48 fixed training holdout frames."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from volokitin_vision.detectors.field import Detector, decode, grouped
from volokitin_vision.detectors.field.net import digest

from . import vismetric17
from .field32_consensus import measure
from .field32_eval import select

PANEL_SHA256 = "370be4d2d268112710e59234b428d10bfd64917a90c3998b2fd5aa13cfc2d4c7"
RECIPE = {"views": [[1.0, 0]], "quality": 1.0, "vote": 0.65, "power": 3.0, "iou": 0.52}


def panel(root):
    """Exclude the 70 frames used for selection, then rotate across prefixes."""
    internal = select(root, "internal", None)
    selected = select(root, "balanced", None)
    used = {f.name for f in selected}
    blocked = {digest(f.path) for f in selected}
    groups = defaultdict(list)
    for f in internal:
        if f.name not in used:
            groups[f.name.split("_")[0]].append(f)
    for group in groups.values():
        group.sort(
            key=lambda f: hashlib.sha256(("speed32:" + f.name).encode()).digest()
        )
    sample, records = [], []
    for i in range(max(map(len, groups.values()), default=0)):
        for name in sorted(groups):
            group = groups[name]
            if i >= len(group):
                continue
            frame = group[i]
            key = digest(frame.path)
            if key in blocked:
                continue
            blocked.add(key)
            sample.append(frame)
            with Image.open(frame.path) as im:
                size = im.size
            records.append(
                {
                    "name": frame.name,
                    "size": size,
                    "sha256": key,
                    "gt": hashlib.sha256(json.dumps(frame.rows).encode()).hexdigest(),
                }
            )
            if len(sample) == 48:
                payload = json.dumps(
                    records, sort_keys=True, separators=(",", ":")
                ).encode()
                if hashlib.sha256(payload).hexdigest() != PANEL_SHA256:
                    raise ValueError("Different CPU panel, image bytes or annotations")
                return sample, records
    raise ValueError("Incomplete CPU panel")


def schedule():
    """Counterbalance execution order, then repeat four pairs in reverse."""
    first = (
        ("base", "fold", "compact", "both"),
        ("fold", "both", "base", "compact"),
        ("compact", "base", "both", "fold"),
        ("both", "compact", "fold", "base"),
    )
    for i in range(48):
        order = (
            first[i % 4]
            if i < 16
            else (("base", "both") if i % 4 in (0, 3) else ("both", "base"))
        )
        yield i, False, order
    for i, order in enumerate(first):
        yield i, True, order[::-1]


def summarize(frames, results, sizes, times, methods):
    """Time ratios use sums over pairs. Repeated frames never count toward AP."""
    before = np.array([item["base"] for item in times])
    summary = {}
    target = None
    for key in methods:
        scores = measure(frames, results[key], sizes, target)
        if target is None:
            target = scores["tp025"]
        after = np.array([item[key] for item in times])
        summary[key] = {
            "metrics": scores,
            "mean": float(np.mean(after)),
            "p50": float(np.median(after)),
            "p95": float(np.quantile(after, 0.95)),
            "aggregate_ratio": float(before.sum() / after.sum()),
            "median_paired_ratio": float(np.median(before / after)),
            "faster": int((before > after).sum()),
        }
    return summary


def _write(path, obj):
    with path.open("x", encoding="utf-8") as file:
        json.dump(obj, file, allow_nan=False, indent=2)


def run(root, checkpoint, output):
    detector = Detector(checkpoint, "cpu")
    if detector.person or detector.net.names != tuple(vismetric17.CLASSES):
        raise ValueError("Expected the ten VisDrone classes")
    # Use the same fixed decoder for each variant, including raw training checkpoints.
    detector.recipe = decode.checked(RECIPE)
    started = time.perf_counter()
    optimized = detector.optimize_cpu()
    preparation = time.perf_counter() - started
    frames, records = panel(root)
    sizes = {r["name"]: r["size"] for r in records}
    runs = list(schedule())
    methods = {
        "base": lambda im: decode.infer(detector.net, im, detector.recipe),
        "fold": lambda im: decode.infer(optimized.net, im, optimized.recipe),
        "compact": lambda im: grouped.infer(detector.net, im, detector.recipe),
        "both": lambda im: grouped.infer(optimized.net, im, optimized.recipe),
    }
    output.mkdir(parents=True, exist_ok=False)
    _write(
        output / "plan.json",
        {
            "step": detector.step,
            "sha256": detector.weights_sha256,
            "recipe": detector.recipe,
            "torch": str(torch.__version__),
            "numpy": np.__version__,
            "platform": platform.platform(),
            "frames": records,
            "panel_sha256": PANEL_SHA256,
            "warmup": frames[0].name,
            "schedule": runs,
            "threads": torch.get_num_threads(),
            "preparation_seconds": preparation,
            "source": {
                Path(p).name: digest(p)
                for p in (__file__, grouped.__file__, decode.__file__)
            },
        },
    )
    with Image.open(frames[0].path) as im:
        image = im.convert("RGB")
    for fn in methods.values():
        fn(image)
    results = {name: {} for name in methods}
    times = []
    with (output / "timing.jsonl").open("x", encoding="utf-8") as log:
        for i, repeat, order in runs:
            f = frames[i]
            with Image.open(f.path) as im:
                image = im.convert("RGB")
            seconds, boxes = {}, {}
            for key in order:
                fn = methods[key]
                start = time.perf_counter()
                values = fn(image)
                seconds[key] = time.perf_counter() - start
                if (
                    not np.isfinite(values).all()
                    or len(values) > 500
                    or np.any(np.diff(values[:, 5]) > 0)
                ):
                    raise ValueError("Invalid prediction")
                if repeat:
                    np.testing.assert_array_equal(values, results[key][f.name])
                else:
                    results[key][f.name] = boxes[key] = values
            dest = output / (f.name + ".npz")
            if not repeat:
                times.append(seconds)
                np.savez(dest, **boxes)
            record = {
                "name": f.name,
                "repeat": repeat,
                "seconds": seconds,
                "sha256": digest(dest),
            }
            log.write(json.dumps(record, allow_nan=False) + "\n")
            log.flush()
            print(
                i,
                repeat,
                f.name,
                round(seconds["base"] / seconds["both"], 3),
                flush=True,
            )
    summary = {
        "all": summarize(frames, results, sizes, times, ("base", "both")),
        "factorial": summarize(frames[:16], results, sizes, times[:16], methods),
    }
    _write(output / "summary.json", summary)
    print(json.dumps(summary, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "checkpoint", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    run(**vars(parser.parse_args()))
