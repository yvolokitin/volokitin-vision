"""Time a loaded VV Field checkpoint, one decoded RGB image per request."""

import argparse
import json
import math
import platform
import statistics
import time
from pathlib import Path

from PIL import Image


def summarize(seconds):
    """Aggregate throughput and per-frame latency using nearest-rank p95."""
    values = sorted(seconds)
    if not values or not all(math.isfinite(x) and x > 0 for x in values):
        raise ValueError("Expected finite positive frame times")
    mean = statistics.fmean(values)
    return {
        "frames": len(values),
        "fps": 1 / mean,
        "mean_ms": 1000 * mean,
        "p50_ms": 1000 * statistics.median(values),
        "p95_ms": 1000 * values[math.ceil(0.95 * len(values)) - 1],
    }


def measure(adapter, paths, warmup, repeats, score):
    """Exclude disk, RGB decoding and model load. Include all prediction work."""
    paths = list(map(Path, paths))
    if not paths or warmup < 1 or repeats < 1 or not 0 <= score <= 1:
        raise ValueError("Expected images, warm-up, repeats and a valid score")
    rows = []
    for i in range(warmup):
        with Image.open(paths[i % len(paths)]) as im:
            adapter.predict_frame(im.convert("RGB"), score)
        adapter.synchronize()
    for repeat in range(repeats):
        for path in paths:
            with Image.open(path) as im:
                rgb = im.convert("RGB")
            adapter.synchronize()
            start = time.perf_counter()
            detections = adapter.predict_frame(rgb, score)
            adapter.synchronize()
            elapsed = time.perf_counter() - start
            rows.append(
                {
                    "file": path.name,
                    "repeat": repeat,
                    "width": rgb.width,
                    "height": rgb.height,
                    "count": len(detections),
                    "seconds": elapsed,
                }
            )
    return {
        "warmup": warmup,
        "repeats": repeats,
        "score": score,
        "summary": summarize(row["seconds"] for row in rows),
        "rows": rows,
    }


def main():
    import torch

    from volokitin_vision import load_model

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "images", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", choices=("mps", "cuda", "cpu"), default="mps")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--score", type=float, default=0.25)
    args = parser.parse_args()
    paths = sorted(
        f
        for f in args.images.iterdir()
        if f.is_file()
        and f.suffix.lower() in (".jpg", ".jpeg", ".png")
        and not f.name.startswith(".")
    )
    if args.limit is not None and not 1 <= args.limit <= len(paths):
        parser.error("Expected a positive limit within the available image count")
    if args.output.exists() or args.output.is_symlink():
        parser.error("Output must be a new file")
    torch.set_num_threads(2)
    model = load_model("field", checkpoint=args.checkpoint, device=args.device)
    adapter = model.adapter
    result = measure(
        adapter, paths[: args.limit], args.warmup, args.repeats, args.score
    )
    result.update(
        device=adapter.device,
        torch=torch.__version__,
        platform=platform.platform(),
        checkpoint_sha256=adapter.weights_sha256,
        recipe=adapter.recipe,
        classes=len(model.categories),
    )
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(json.dumps(result["summary"]))


if __name__ == "__main__":
    main()
